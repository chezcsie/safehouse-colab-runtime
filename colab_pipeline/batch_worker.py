# -*- coding: utf-8 -*-
"""
Safehouse 模式 B — 離線批次 3D 生成佇列處理器（Batch Queue Processor）。

完全對齊 E:\\AntiG_WS\\Safehouse\\schemas\\batch_manifest.schema.json 契約：
1. 支援讀取：
   - 指定的 pending_batch.zip（內含 manifest.json 與 items/{garmentId}/front_studio.png）
   - 或 Google Drive 佇列資料夾 Safehouse_Queue/incoming/（自動偵測其中的 pending_batch.zip 或子資料夾）
2. 逐一對每件服飾執行：
   - Hunyuan3D-2mv（正背面雙圖）或 TRELLIS.2 生成 raw_generated.glb
   - 立即釋放 CUDA VRAM
   - Headless Blender auto_rig_garment.py 自動綁骨、減面（25k~40k tris）、貼圖 <= 1024、計算 hideBodyParts
3. 產出 safehouse_3d_results.zip，內含嚴格符合 resultsManifest 結構的 results_manifest.json，
   以及每個單品的 results/{garmentId}/{standalone_garment.glb, rigged_garment.glb, meta.json}。
4. 佇列處理完成並寫入 Google Drive 輸出資料夾後，自動呼叫 google.colab.runtime.unassign() 保護算力。
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import tempfile
import time
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from generator_backends import (
    DEFAULT_BACKEND,
    SafehousePipelineError,
    configure_hf_cache,
    normalize_backend_name,
    run_full_3d_pipeline,
    unload_vram,
    validate_category,
)
from idle_watchdog import (
    detect_gpu_profile,
    estimate_compute_units,
    unassign_colab_runtime,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("safehouse.batch_worker")


def _discover_batch_tasks_from_dir(incoming_dir: Path, default_backend: str) -> Optional[Dict[str, Any]]:
    """
    若 incoming_dir 下沒有 pending_batch.zip，嘗試讀取 manifest.json 或掃描子資料夾。
    """
    manifest_file = incoming_dir / "manifest.json"
    if manifest_file.exists():
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
        return {"mode": "dir_manifest", "root": incoming_dir, "manifest": data}

    # 掃描包含 front_studio.png 的單品子資料夾
    items: List[Dict[str, Any]] = []
    for sub in sorted(incoming_dir.iterdir()):
        if not sub.is_dir():
            continue
        front = sub / "front_studio.png"
        if not front.exists():
            continue
        back = sub / "back_studio.png"
        meta_file = sub / "item.json"
        item_meta: Dict[str, Any] = {}
        if meta_file.exists():
            try:
                item_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                item_meta = {}

        garment_id = str(item_meta.get("garmentId") or sub.name)
        items.append(
            {
                "garmentId": garment_id,
                "sku": str(item_meta.get("sku") or ""),
                "name": str(item_meta.get("name") or garment_id),
                "category": str(item_meta.get("category") or "outer"),
                "backend": str(item_meta.get("backend") or default_backend),
                "frontStudioEntry": f"{sub.name}/front_studio.png",
                "backStudioEntry": f"{sub.name}/back_studio.png" if back.exists() else None,
            }
        )

    if not items:
        return None

    return {
        "mode": "dir_scan",
        "root": incoming_dir,
        "manifest": {
            "manifestType": "pending_batch",
            "schemaVersion": "1.0.0",
            "batchId": f"drive_scan_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
            "createdAt": datetime.now(timezone.utc).isoformat(),
            "defaultBackend": default_backend,
            "items": items,
        },
    }


def _safe_archive_processed_zip(zip_path: Path, processed_dir: Path) -> None:
    """將已處理的 pending_batch.zip 移至 processed/ 歸檔（不執行永久刪除）。"""
    processed_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dest = processed_dir / f"{stamp}_{zip_path.name}"
    shutil.move(str(zip_path), str(dest))
    logger.info("[Batch] 已將處理完畢的批次包歸檔至：%s", dest)


def process_pending_zip(
    pending_zip_path: Path,
    output_zip_path: Path,
    default_backend: str = DEFAULT_BACKEND,
    blender_bin: Optional[str] = None,
) -> Path:
    """
    處理單一 pending_batch.zip，產出完全符合 batch_manifest.schema.json 的 safehouse_3d_results.zip。
    """
    if not pending_zip_path.exists():
        raise FileNotFoundError(f"找不到待處理的批次壓縮檔：{pending_zip_path}")

    with tempfile.TemporaryDirectory(prefix="safehouse_batch_") as tmp_str:
        tmp_root = Path(tmp_str)
        extract_dir = tmp_root / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(pending_zip_path, "r") as zf:
            zf.extractall(extract_dir)

        manifest_path = extract_dir / "manifest.json"
        if not manifest_path.exists():
            raise ValueError(f"{pending_zip_path.name} 內缺少必填的 manifest.json。")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return _execute_manifest_batch(
            manifest=manifest,
            input_root=extract_dir,
            output_zip_path=output_zip_path,
            default_backend=default_backend,
            work_root=tmp_root / "work",
            blender_bin=blender_bin,
        )


def _execute_manifest_batch(
    manifest: Dict[str, Any],
    input_root: Path,
    output_zip_path: Path,
    default_backend: str,
    work_root: Path,
    blender_bin: Optional[str] = None,
) -> Path:
    """執行 manifest.json 內列出的所有服飾 3D 生成與綁骨，並打包 safehouse_3d_results.zip。"""
    configure_hf_cache()
    gpu_profile = detect_gpu_profile()

    if manifest.get("manifestType") != "pending_batch":
        raise ValueError(f"無效的 manifestType：{manifest.get('manifestType')}，預期為 pending_batch。")

    batch_id = str(manifest.get("batchId") or f"batch_{uuid.uuid4().hex[:8]}")
    batch_default_backend = normalize_backend_name(manifest.get("defaultBackend") or default_backend)
    items = list(manifest.get("items") or [])
    if not items:
        raise ValueError("pending_batch manifest.json 中沒有任何待處理單品（items 為空）。")

    results_stage_dir = work_root / "results_stage"
    results_stage_dir.mkdir(parents=True, exist_ok=True)

    result_items: List[Dict[str, Any]] = []
    total_cu = 0.0

    for idx, item in enumerate(items, start=1):
        garment_id = str(item.get("garmentId") or "").strip()
        if not garment_id:
            logger.warning("[Batch] 第 %d 筆資料缺少 garmentId，略過。", idx)
            continue

        item_backend = batch_default_backend
        t0 = time.perf_counter()
        try:
            item_backend = normalize_backend_name(item.get("backend") or batch_default_backend)
            category = validate_category(str(item.get("category") or ""))
            front_rel = str(item.get("frontStudioEntry") or "").lstrip("/\\")
            back_rel = item.get("backStudioEntry")

            front_path = input_root / front_rel
            back_path = (input_root / str(back_rel).lstrip("/\\")) if back_rel else None

            logger.info(
                "[Batch %s] (%d/%d) 開始處理 garmentId=%s, category=%s, backend=%s",
                batch_id,
                idx,
                len(items),
                garment_id,
                category,
                item_backend,
            )

            item_work = work_root / "items" / garment_id
            gen_out = run_full_3d_pipeline(
                front_image_path=front_path,
                back_image_path=back_path,
                category=category,
                work_dir=item_work,
                backend=item_backend,
                gpu_profile=gpu_profile,
                blender_bin=blender_bin,
            )

            rel_prefix = f"results/{garment_id}"
            dest_dir = results_stage_dir / "results" / garment_id
            dest_dir.mkdir(parents=True, exist_ok=True)

            shutil.copy2(gen_out.standalone_glb_path, dest_dir / "standalone_garment.glb")
            shutil.copy2(gen_out.rigged_glb_path, dest_dir / "rigged_garment.glb")
            shutil.copy2(gen_out.meta_json_path, dest_dir / "meta.json")

            elapsed = round(time.perf_counter() - t0, 2)
            cu = estimate_compute_units(elapsed, gpu_profile.tier)
            total_cu = round(total_cu + cu, 4)

            result_items.append(
                {
                    "garmentId": garment_id,
                    "status": "READY",
                    "backend": item_backend,
                    "standaloneGlbEntry": f"{rel_prefix}/standalone_garment.glb",
                    "riggedGlbEntry": f"{rel_prefix}/rigged_garment.glb",
                    "metaJsonEntry": f"{rel_prefix}/meta.json",
                    "hideBodyParts": gen_out.hide_body_parts,
                    "polyCount": int(gen_out.poly_count),
                    "colabComputeUnits": cu,
                    "elapsedSec": elapsed,
                    "errorMessage": None,
                }
            )
            logger.info(
                "[Batch %s] (%d/%d) %s 成功！面數=%d，CU=%.4f，耗時=%.2fs",
                batch_id,
                idx,
                len(items),
                garment_id,
                gen_out.poly_count,
                cu,
                elapsed,
            )
        except SafehousePipelineError as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            cu = estimate_compute_units(elapsed, gpu_profile.tier)
            total_cu = round(total_cu + cu, 4)
            logger.error("[Batch %s] %s 失敗（%s）：%s", batch_id, garment_id, exc.code, exc.message)
            result_items.append(
                {
                    "garmentId": garment_id,
                    "status": "FAILED",
                    "backend": item_backend,
                    "standaloneGlbEntry": None,
                    "riggedGlbEntry": None,
                    "metaJsonEntry": None,
                    "hideBodyParts": [],
                    "polyCount": 0,
                    "colabComputeUnits": cu,
                    "elapsedSec": elapsed,
                    "errorMessage": exc.message,
                }
            )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            cu = estimate_compute_units(elapsed, gpu_profile.tier)
            total_cu = round(total_cu + cu, 4)
            logger.exception("[Batch %s] %s 發生未預期錯誤：%s", batch_id, garment_id, exc)
            result_items.append(
                {
                    "garmentId": garment_id,
                    "status": "FAILED",
                    "backend": item_backend,
                    "standaloneGlbEntry": None,
                    "riggedGlbEntry": None,
                    "metaJsonEntry": None,
                    "hideBodyParts": [],
                    "polyCount": 0,
                    "colabComputeUnits": cu,
                    "elapsedSec": elapsed,
                    "errorMessage": f"批次處理發生未預期錯誤：{exc}",
                }
            )
        finally:
            unload_vram()

    results_manifest: Dict[str, Any] = {
        "manifestType": "safehouse_3d_results",
        "schemaVersion": "1.0.0",
        "batchId": batch_id,
        "completedAt": datetime.now(timezone.utc).isoformat(),
        "gpuTier": gpu_profile.device_name,
        "totalColabComputeUnits": round(total_cu, 4),
        "items": result_items,
    }

    manifest_out = results_stage_dir / "results_manifest.json"
    manifest_out.write_text(json.dumps(results_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    output_zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(manifest_out, arcname="results_manifest.json")
        results_root = results_stage_dir / "results"
        if results_root.exists():
            for file_path in sorted(results_root.rglob("*")):
                if file_path.is_file():
                    arc = file_path.relative_to(results_stage_dir).as_posix()
                    zf.write(file_path, arcname=arc)

    logger.info(
        "[Batch %s] 已輸出批次成果包：%s（共 %d 筆，總計 %.4f CU）",
        batch_id,
        output_zip_path,
        len(result_items),
        total_cu,
    )
    return output_zip_path


def run_drive_queue_processor(
    queue_root: Path = Path("/content/drive/MyDrive/Safehouse_Queue"),
    pending_zip: Optional[Path] = None,
    default_backend: str = DEFAULT_BACKEND,
    auto_disconnect: bool = True,
    blender_bin: Optional[str] = None,
) -> List[Path]:
    """
    模式 B 主入口：
    1. 若有指定 pending_zip，直接處理並輸出 safehouse_3d_results.zip。
    2. 否則掃描 queue_root/incoming/ 內的 *.zip 或單品資料夾，依序產出結果至 queue_root/outgoing/。
    3. 全部佇列處理完畢後，若 auto_disconnect=True 則自動呼叫 google.colab.runtime.unassign() 省錢斷線。
    """
    produced_zips: List[Path] = []
    outgoing_dir = queue_root / "outgoing"
    processed_dir = queue_root / "processed"
    incoming_dir = queue_root / "incoming"

    try:
        if pending_zip is not None:
            out_zip = outgoing_dir / "safehouse_3d_results.zip"
            produced_zips.append(
                process_pending_zip(
                    pending_zip_path=pending_zip,
                    output_zip_path=out_zip,
                    default_backend=default_backend,
                    blender_bin=blender_bin,
                )
            )
        else:
            incoming_dir.mkdir(parents=True, exist_ok=True)
            outgoing_dir.mkdir(parents=True, exist_ok=True)

            zip_files = sorted(incoming_dir.glob("*.zip"))
            if zip_files:
                for zpath in zip_files:
                    out_name = f"safehouse_3d_results_{zpath.stem}.zip"
                    out_zip = outgoing_dir / out_name
                    res_zip = process_pending_zip(
                        pending_zip_path=zpath,
                        output_zip_path=out_zip,
                        default_backend=default_backend,
                        blender_bin=blender_bin,
                    )
                    # 同時保留一份固定檔名 safehouse_3d_results.zip 方便最新匯入
                    latest_zip = outgoing_dir / "safehouse_3d_results.zip"
                    shutil.copy2(res_zip, latest_zip)
                    produced_zips.append(res_zip)
                    _safe_archive_processed_zip(zpath, processed_dir)
            else:
                discovered = _discover_batch_tasks_from_dir(incoming_dir, default_backend)
                if discovered is None:
                    logger.info("[Batch] %s 內目前沒有待處理之 pending_batch.zip 或服飾資料夾。", incoming_dir)
                else:
                    with tempfile.TemporaryDirectory(prefix="safehouse_dirbatch_") as tmp_str:
                        out_zip = outgoing_dir / "safehouse_3d_results.zip"
                        res_zip = _execute_manifest_batch(
                            manifest=discovered["manifest"],
                            input_root=discovered["root"],
                            output_zip_path=out_zip,
                            default_backend=default_backend,
                            work_root=Path(tmp_str),
                            blender_bin=blender_bin,
                        )
                        produced_zips.append(res_zip)
    finally:
        unload_vram()
        if auto_disconnect:
            unassign_colab_runtime("模式 B 批次佇列處理已全部結束，自動釋放 Colab GPU 執行階段。")

    return produced_zips


def main() -> None:
    parser = argparse.ArgumentParser(description="Safehouse 模式 B 離線批次 3D 佇列處理器")
    parser.add_argument(
        "--queue-root",
        type=Path,
        default=Path("/content/drive/MyDrive/Safehouse_Queue"),
        help="Google Drive 佇列根目錄（預設 /content/drive/MyDrive/Safehouse_Queue）",
    )
    parser.add_argument(
        "--pending-zip",
        type=Path,
        default=None,
        help="直接指定單一 pending_batch.zip 路徑（覆寫掃描模式）",
    )
    parser.add_argument(
        "--backend",
        default=DEFAULT_BACKEND,
        choices=["hunyuan3d_2mv", "trellis_2"],
        help="預設 3D 生成引擎（若項目未指定時套用）",
    )
    parser.add_argument(
        "--no-auto-disconnect",
        action="store_true",
        help="停用批次完成後自動呼叫 google.colab.runtime.unassign()（僅供除錯使用）",
    )
    args = parser.parse_args()

    outputs = run_drive_queue_processor(
        queue_root=args.queue_root,
        pending_zip=args.pending_zip,
        default_backend=args.backend,
        auto_disconnect=not args.no_auto_disconnect,
    )
    for p in outputs:
        print(f"已完成批次產出：{p}")


if __name__ == "__main__":
    main()
