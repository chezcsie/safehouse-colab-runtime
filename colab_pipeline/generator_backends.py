# -*- coding: utf-8 -*-
"""
Safehouse 3D 生成後端與 Headless Blender 自動綁骨調度模組。

設計原則（不可違反之硬性規定）：
1. 零程式化幾何備援（Zero Procedural Fallback）與零 Alpha 擠出：
   絕不使用 Box/Cylinder/Sphere 或 Alpha 輪廓擠出偽造服飾模型；
   若 Hunyuan3D-2mv 或 TRELLIS.2 無法載入或推論失敗，必須明確拋出錯誤。
2. 支援可切換之雙 3D 生成引擎：
   - hunyuan3d_2mv（預設）：使用正面與背面棚拍圖進行多視角 3D 重建與 PBR 貼圖烘焙。
   - trellis_2：使用 TRELLIS.2 進行高精細 3D 網格生成與貼圖烘焙。
3. 乾淨釋放 VRAM：
   在呼叫 Headless Blender 進行自動綁骨前，必須完整刪除模型管線並執行
   gc.collect() 與 torch.cuda.empty_cache()，確保 L4 (22.5GB) 不發生 OOM。
4. 嚴格 GLB 輸出規格：
   禁止 Draco 壓縮（KHR_draco_mesh_compression）、目標面數 25,000 ~ 40,000 tris、
   貼圖解析度上限 1024x1024。
"""

from __future__ import annotations

import gc
import json
import logging
import os
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from PIL import Image  # type: ignore
except ImportError:
    Image = None  # type: ignore

from idle_watchdog import GpuProfile, detect_gpu_profile

logger = logging.getLogger("safehouse.generator_backends")

DEFAULT_BACKEND: str = "hunyuan3d_2mv"
SUPPORTED_BACKENDS: Tuple[str, ...] = ("hunyuan3d_2mv", "trellis_2")
SUPPORTED_CATEGORIES: Tuple[str, ...] = (
    "inner",
    "mid",
    "outer",
    "bottom",
    "shoes",
    "accessory",
)


@dataclass
class GenerationOutput:
    """單件服飾 3D 生成與 Blender 綁骨完成後之輸出結構。"""

    raw_glb_path: Path
    standalone_glb_path: Path
    rigged_glb_path: Path
    meta_json_path: Path
    poly_count: int
    hide_body_parts: List[str]
    backend: str
    elapsed_generation_sec: float
    elapsed_blender_sec: float
    total_elapsed_sec: float


class SafehousePipelineError(RuntimeError):
    """帶有標準契約錯誤碼與繁體中文診斷訊息之管線例外。"""

    def __init__(
        self,
        code: str,
        message: str,
        retryable: bool = False,
        details: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details = details


def normalize_backend_name(backend: Optional[str]) -> str:
    """驗證並標準化 3D 生成引擎名稱，僅允許 hunyuan3d_2mv 或 trellis_2。"""
    if not backend:
        return DEFAULT_BACKEND
    cleaned = backend.strip().lower()
    if cleaned not in SUPPORTED_BACKENDS:
        raise SafehousePipelineError(
            code="UNSUPPORTED_BACKEND",
            message=f"不支援的 3D 生成引擎：{backend}。僅支援 {', '.join(SUPPORTED_BACKENDS)}。",
            retryable=False,
            details=f"received_backend={backend}",
        )
    return cleaned


def validate_category(category: str) -> str:
    """驗證服飾層級分類是否符合契約枚舉。"""
    cleaned = (category or "").strip().lower()
    if cleaned not in SUPPORTED_CATEGORIES:
        raise SafehousePipelineError(
            code="UNSUPPORTED_CATEGORY",
            message=f"不支援的服飾分類：{category}。僅支援 {', '.join(SUPPORTED_CATEGORIES)}。",
            retryable=False,
            details=f"received_category={category}",
        )
    return cleaned


def configure_hf_cache(cache_dir: Optional[Path] = None) -> Path:
    """
    設定 HuggingFace 快取路徑至 Google Drive（若未指定則使用環境變數或預設目錄），
    避免每次重開 Colab 重複下載數十 GB 權重。
    """
    if cache_dir is None:
        env_cache = os.environ.get("SAFEHOUSE_HF_CACHE") or os.environ.get("HF_HOME")
        if env_cache:
            cache_dir = Path(env_cache)
        elif Path("/content/drive/MyDrive").exists():
            cache_dir = Path("/content/drive/MyDrive/Safehouse_HF_Cache")
        else:
            cache_dir = Path.home() / ".cache" / "safehouse_hf"

    cache_dir.mkdir(parents=True, exist_ok=True)
    hub_dir = cache_dir / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(hub_dir)
    os.environ["HUGGINGFACE_HUB_CACHE"] = str(hub_dir)
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    logger.info("[HF Cache] 模型快取目錄設定為：%s", cache_dir)
    return cache_dir


# 全域管線快取（單例模式；切換後端或啟動 Blender 前會強制清空釋放 VRAM）
_LOADED_PIPELINE: Dict[str, Any] = {}


def unload_vram() -> None:
    """
    在執行 Headless Blender 之前，徹底釋放 PyTorch 模型與 CUDA VRAM，
    防止在 L4 (22.5GB) 環境同時載入 AI 模型與 Blender 時發生記憶體不足。
    """
    if _LOADED_PIPELINE:
        keys = list(_LOADED_PIPELINE.keys())
        for key in keys:
            obj = _LOADED_PIPELINE.pop(key, None)
            del obj
        logger.info("[VRAM] 已卸載快取中的 3D 生成模型：%s", keys)

    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            logger.info(
                "[VRAM] CUDA 快取已清空，目前可用 VRAM：%.2f GB / %.2f GB",
                free_bytes / (1024 ** 3),
                total_bytes / (1024 ** 3),
            )
    except Exception as exc:
        logger.debug("[VRAM] 略過 CUDA 清理（非 GPU 環境或 torch 未載入）：%s", exc)


def prepare_studio_rgba(
    input_path: Path,
    output_path: Path,
    max_size: int = 1024,
) -> Path:
    """
    標準化棚拍輸入影像為 RGBA 透明背景正方形 PNG（<= 1024x1024）。
    若輸入影像尚未去背（Alpha 全不透明），會嘗試呼叫 rembg 自動去背。
    """
    if not input_path.exists():
        raise SafehousePipelineError(
            code="INVALID_REQUEST",
            message=f"找不到輸入圖片檔案：{input_path.name}",
            retryable=False,
        )

    if Image is None:
        raise SafehousePipelineError(
            code="GENERATION_FAILED",
            message="缺少 Pillow (PIL) 套件，請先安裝 requirements_colab.txt。",
            retryable=False,
        )

    img = Image.open(input_path).convert("RGBA")
    alpha_extrema = img.getchannel("A").getextrema()
    has_transparency = alpha_extrema[0] < 250

    if not has_transparency:
        logger.info("[影像前處理] %s 缺少透明通道，嘗試使用 rembg 自動去背...", input_path.name)
        try:
            from rembg import remove  # type: ignore

            img = remove(img).convert("RGBA")
        except Exception as exc:
            logger.warning(
                "[影像前處理] rembg 去背失敗（%s），將保留原圖繼續送入 3D 管線。",
                exc,
            )

    # 等比例置中填補為正方形，避免服飾長寬比變形
    width, height = img.size
    side = max(width, height)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    offset_x = (side - width) // 2
    offset_y = (side - height) // 2
    canvas.paste(img, (offset_x, offset_y), img)

    if side > max_size:
        canvas = canvas.resize((max_size, max_size), Image.Resampling.LANCZOS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")
    return output_path


def inspect_glb_structure(glb_path: Path) -> Dict[str, Any]:
    """
    解析二進位 GLB 標頭與 JSON Chunk，驗證：
    1. 合法的 glTF 2.0 格式。
    2. 絕對不包含 KHR_draco_mesh_compression（禁用 Draco 壓縮）。
    3. 具備有效網格與頂點資料（禁止空模型）。
    """
    if not glb_path.exists() or glb_path.stat().st_size < 20:
        raise SafehousePipelineError(
            code="GENERATION_FAILED",
            message=f"GLB 檔案遺失或檔案過小：{glb_path.name}",
            retryable=True,
        )

    with glb_path.open("rb") as f:
        header = f.read(12)
        magic, version, total_len = struct.unpack("<III", header)
        if magic != 0x46546C67 or version != 2:
            raise SafehousePipelineError(
                code="GENERATION_FAILED",
                message=f"無效的 glTF 2.0 二進位格式：{glb_path.name}",
                retryable=False,
            )
        chunk_header = f.read(8)
        chunk_len, chunk_type = struct.unpack("<II", chunk_header)
        if chunk_type != 0x4E4F534A:
            raise SafehousePipelineError(
                code="GENERATION_FAILED",
                message=f"GLB 缺少 JSON 區塊：{glb_path.name}",
                retryable=False,
            )
        json_bytes = f.read(chunk_len)

    gltf = json.loads(json_bytes.decode("utf-8"))
    used_ext = set(gltf.get("extensionsUsed") or [])
    req_ext = set(gltf.get("extensionsRequired") or [])
    if "KHR_draco_mesh_compression" in used_ext or "KHR_draco_mesh_compression" in req_ext:
        raise SafehousePipelineError(
            code="BLENDER_RIG_FAILED",
            message=f"檢測到禁止使用的 Draco 壓縮擴充（KHR_draco_mesh_compression）：{glb_path.name}",
            retryable=False,
        )

    meshes = gltf.get("meshes") or []
    if not meshes:
        raise SafehousePipelineError(
            code="GENERATION_FAILED",
            message=f"GLB 檔案未包含任何 3D 網格：{glb_path.name}",
            retryable=True,
        )

    accessors = gltf.get("accessors") or []
    tri_count = 0
    for mesh in meshes:
        for prim in mesh.get("primitives", []):
            indices_idx = prim.get("indices")
            if indices_idx is not None and 0 <= indices_idx < len(accessors):
                tri_count += int(accessors[indices_idx].get("count", 0)) // 3
            else:
                pos_idx = prim.get("attributes", {}).get("POSITION")
                if pos_idx is not None and 0 <= pos_idx < len(accessors):
                    tri_count += int(accessors[pos_idx].get("count", 0)) // 3

    return {
        "file_size_bytes": glb_path.stat().st_size,
        "mesh_count": len(meshes),
        "triangle_count": tri_count,
        "has_skins": bool(gltf.get("skins")),
        "extensions_used": sorted(used_ext),
        "extras": gltf.get("extras") or {},
    }


def _ensure_repo_on_syspath(repo_dir_env: str, default_paths: List[str]) -> None:
    """將 Colab 上複製的開源模型專案目錄加入 Python sys.path。"""
    candidates = []
    env_val = os.environ.get(repo_dir_env)
    if env_val:
        candidates.append(env_val)
    candidates.extend(default_paths)

    for path_str in candidates:
        p = Path(path_str)
        if p.exists() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
            logger.info("[Backend] 已加入模組路徑：%s", p)


def _purge_corrupted_hy3d_cache() -> None:
    """清除 HuggingFace 快取中受損或未下載完全的 Hunyuan3D / safetensors 檔案。"""
    hf_home = Path(os.environ.get("HF_HOME", "/content/hf_cache"))
    if not hf_home.exists():
        return
    for st_file in hf_home.rglob("*.safetensors"):
        try:
            # 清理壞檔與僅佔幾 KB 的錯誤指標檔，或當重新載入失敗時清除整個模型快取夾
            st_file.unlink()
        except Exception:
            pass
    for cache_dir in list(hf_home.glob("**/models--tencent--Hunyuan3D*")):
        if cache_dir.is_dir():
            logger.warning("[Hunyuan3D-2mv] 清除受損模型快取目錄：%s", cache_dir)
            shutil.rmtree(cache_dir, ignore_errors=True)


def _is_corrupted_safetensors_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "header too large" in msg
        or "deserializing header" in msg
        or "safetensorerror" in type(exc).__name__.lower()
        or "safetensor" in msg and "header" in msg
    )


def _load_hy3d_shape_pipeline(
    pipeline_cls: Any,
    shape_model_id: str,
    shape_subfolder: str,
) -> Any:
    """載入 Hunyuan3D-2mv 形狀模型；若遇 safetensors 快取毀損自動清除並重下載 1 次。"""
    for attempt in range(2):
        try:
            return pipeline_cls.from_pretrained(
                shape_model_id,
                subfolder=shape_subfolder,
                use_safetensors=True,
                variant="fp16",
            )
        except Exception as exc:
            if attempt == 0 and _is_corrupted_safetensors_error(exc):
                logger.warning(
                    "[Hunyuan3D-2mv] 偵測到 safetensors 快取檔毀損（%s），自動清除快取並重新下載...",
                    exc,
                )
                _purge_corrupted_hy3d_cache()
                continue
            msg = str(exc)
            if "Missing key(s) in state_dict" in msg and "SingleImageEncoder" in msg:
                raise SafehousePipelineError(
                    code="GENERATION_FAILED",
                    message=(
                        "Hunyuan3D-2mv 影像編碼器權重版本不相容（需 transformers==4.48.3）。"
                        "請在 Colab 重新執行一次 Cell 1 → Cell 3 → Cell 4 即可自動修復。"
                    ),
                    retryable=True,
                    details=msg[:800],
                ) from exc
            raise


def generate_raw_mesh_hunyuan3d_2mv(
    front_rgba_path: Path,
    back_rgba_path: Optional[Path],
    out_raw_glb: Path,
    gpu_profile: GpuProfile,
) -> Path:
    """
    使用騰訊 Hunyuan3D-2mv（多視角）建立真實 3D 服飾網格與 PBR 貼圖。
    依據 GPU 等級（L4 vs A100）自動調整八叉樹解析度與採樣步數。
    """
    configure_hf_cache()
    _ensure_repo_on_syspath(
        "SAFEHOUSE_HY3D_REPO",
        ["/content/Hunyuan3D-2", "/content/Hunyuan3D-2.1", "/opt/Hunyuan3D-2"],
    )

    try:
        import torch  # type: ignore
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline  # type: ignore
        from hy3dgen.texgen import Hunyuan3DPaintPipeline  # type: ignore
    except ImportError as exc:
        raise SafehousePipelineError(
            code="GENERATION_FAILED",
            message=(
                "無法載入 Hunyuan3D-2mv 套件（hy3dgen）。請確認已在 Colab Cell 3 安裝 "
                "Hunyuan3D-2 並設定 SAFEHOUSE_HY3D_REPO。"
            ),
            retryable=False,
            details=str(exc),
        ) from exc

    if not torch.cuda.is_available():
        raise SafehousePipelineError(
            code="GENERATION_FAILED",
            message="偵測不到可用之 CUDA GPU，Hunyuan3D-2mv 需要 L4 或 A100 GPU 才能推論。",
            retryable=False,
        )

    shape_model_id = os.environ.get("SAFEHOUSE_HY3D_MODEL_ID", "tencent/Hunyuan3D-2mv")
    shape_subfolder = os.environ.get("SAFEHOUSE_HY3D_SUBFOLDER", "hunyuan3d-dit-v2-mv")
    tex_model_id = os.environ.get("SAFEHOUSE_HY3D_TEX_MODEL_ID", "tencent/Hunyuan3D-2")

    if Image is None:
        raise SafehousePipelineError(
            code="GENERATION_FAILED",
            message="缺少 Pillow (PIL) 套件，請先安裝 requirements_colab.txt。",
            retryable=False,
        )
    front_img = Image.open(front_rgba_path).convert("RGBA")
    if back_rgba_path is not None and back_rgba_path.exists():
        back_img = Image.open(back_rgba_path).convert("RGBA")
        mv_images: Any = {"front": front_img, "back": back_img}
        logger.info("[Hunyuan3D-2mv] 使用正面 + 背面雙視角輸入進行 3D 形狀重建...")
    else:
        mv_images = {"front": front_img}
        logger.info("[Hunyuan3D-2mv] 未提供背面圖，僅以正面棚拍圖進行重建...")

    try:
        shape_pipe = _LOADED_PIPELINE.get("hy3d_shape")
        if shape_pipe is None:
            logger.info("[Hunyuan3D-2mv] 載入形狀生成管線：%s (%s)", shape_model_id, shape_subfolder)
            shape_pipe = _load_hy3d_shape_pipeline(
                Hunyuan3DDiTFlowMatchingPipeline,
                shape_model_id,
                shape_subfolder,
            )
            _LOADED_PIPELINE["hy3d_shape"] = shape_pipe

        mesh = shape_pipe(
            image=mv_images,
            num_inference_steps=gpu_profile.recommended_num_steps,
            octree_resolution=gpu_profile.recommended_octree_resolution,
            num_chunks=20000,
            generator=torch.manual_seed(42),
            output_type="trimesh",
        )[0]

        # 為了讓 L4 (22.5GB) 在貼圖烘焙階段不爆記憶體，先釋放形狀模型
        if gpu_profile.tier == "L4":
            _LOADED_PIPELINE.pop("hy3d_shape", None)
            del shape_pipe
            gc.collect()
            torch.cuda.empty_cache()

        tex_pipe = _LOADED_PIPELINE.get("hy3d_tex")
        if tex_pipe is None:
            logger.info("[Hunyuan3D-2mv] 載入貼圖生成管線：%s", tex_model_id)
            tex_pipe = Hunyuan3DPaintPipeline.from_pretrained(tex_model_id)
            _LOADED_PIPELINE["hy3d_tex"] = tex_pipe

        tex_views = [front_img]
        if back_rgba_path is not None and back_rgba_path.exists():
            tex_views.append(Image.open(back_rgba_path).convert("RGBA"))

        textured_mesh = tex_pipe(mesh, image=tex_views if len(tex_views) > 1 else front_img)
        out_raw_glb.parent.mkdir(parents=True, exist_ok=True)
        textured_mesh.export(str(out_raw_glb), file_type="glb")

    except torch.cuda.OutOfMemoryError as exc:
        unload_vram()
        raise SafehousePipelineError(
            code="GPU_OOM",
            message="GPU 記憶體（VRAM）不足，Hunyuan3D-2mv 推論中斷。建議切換為單件處理或升級至 A100。",
            retryable=True,
            details=str(exc),
        ) from exc
    except SafehousePipelineError:
        raise
    except Exception as exc:
        raise SafehousePipelineError(
            code="GENERATION_FAILED",
            message=f"Hunyuan3D-2mv 3D 生成失敗：{exc}",
            retryable=True,
            details=repr(exc),
        ) from exc
    finally:
        # 啟動 Headless Blender 前一律完整清空 VRAM
        unload_vram()

    inspect_glb_structure(out_raw_glb)
    return out_raw_glb


def generate_raw_mesh_trellis_2(
    front_rgba_path: Path,
    back_rgba_path: Optional[Path],
    out_raw_glb: Path,
    gpu_profile: GpuProfile,
) -> Path:
    """
    使用 Microsoft TRELLIS.2 建立高精細 3D 服飾網格並匯出無 Draco 壓縮之 GLB。
    """
    configure_hf_cache()
    _ensure_repo_on_syspath(
        "SAFEHOUSE_TRELLIS2_REPO",
        ["/content/TRELLIS.2", "/content/TRELLIS", "/opt/TRELLIS.2"],
    )

    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise SafehousePipelineError(
            code="GENERATION_FAILED",
            message="無法匯入 PyTorch，請確認執行環境。",
            retryable=False,
            details=str(exc),
        ) from exc

    if not torch.cuda.is_available():
        raise SafehousePipelineError(
            code="GENERATION_FAILED",
            message="偵測不到可用之 CUDA GPU，TRELLIS.2 需要 L4 或 A100 GPU 才能推論。",
            retryable=False,
        )

    # 嘗試載入 TRELLIS.2（或相容之 TRELLIS 管線介面）
    pipeline_cls = None
    to_glb_fn = None
    try:
        from trellis2.pipelines import Trellis2ImageTo3DPipeline  # type: ignore
        import o_voxel.postprocess  # type: ignore

        pipeline_cls = Trellis2ImageTo3DPipeline
        to_glb_fn = ("o_voxel", o_voxel.postprocess.to_glb)
    except ImportError:
        try:
            from trellis.pipelines import TrellisImageTo3DPipeline  # type: ignore
            from trellis.utils import postprocessing_utils  # type: ignore

            pipeline_cls = TrellisImageTo3DPipeline
            to_glb_fn = ("trellis_v1", postprocessing_utils.to_glb)
        except ImportError as exc:
            raise SafehousePipelineError(
                code="GENERATION_FAILED",
                message=(
                    "無法載入 TRELLIS.2 套件（trellis2 / o_voxel）。"
                    "請確認已在 Colab Cell 3 安裝 TRELLIS.2 並設定 SAFEHOUSE_TRELLIS2_REPO。"
                ),
                retryable=False,
                details=str(exc),
            ) from exc

    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    model_id = os.environ.get("SAFEHOUSE_TRELLIS2_MODEL_ID", "microsoft/TRELLIS.2-4B")
    if Image is None:
        raise SafehousePipelineError(
            code="GENERATION_FAILED",
            message="缺少 Pillow (PIL) 套件，請先安裝 requirements_colab.txt。",
            retryable=False,
        )
    front_img = Image.open(front_rgba_path).convert("RGBA")

    try:
        pipe = _LOADED_PIPELINE.get("trellis2")
        if pipe is None:
            logger.info("[TRELLIS.2] 載入管線：%s", model_id)
            pipe = pipeline_cls.from_pretrained(model_id)
            pipe.cuda()
            _LOADED_PIPELINE["trellis2"] = pipe

        # 依據是否提供背面圖與管線是否支援多視角決定呼叫方式
        if (
            back_rgba_path is not None
            and back_rgba_path.exists()
            and hasattr(pipe, "run_multi_image")
        ):
            back_img = Image.open(back_rgba_path).convert("RGBA")
            logger.info("[TRELLIS.2] 使用正反雙圖 run_multi_image 模式推論...")
            outputs = pipe.run_multi_image([front_img, back_img], seed=42)
        else:
            logger.info("[TRELLIS.2] 使用單圖正面棚拍 run 模式推論...")
            outputs = pipe.run(front_img, seed=42)

        out_raw_glb.parent.mkdir(parents=True, exist_ok=True)
        mode_tag, converter = to_glb_fn
        if mode_tag == "o_voxel":
            mesh = outputs[0]
            glb = converter(
                vertices=mesh.vertices,
                faces=mesh.faces,
                attr_volume=mesh.attrs,
                coords=mesh.coords,
                attr_layout=mesh.layout,
                voxel_size=mesh.voxel_size,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=gpu_profile.recommended_target_tris,
                texture_size=gpu_profile.recommended_texture_size,
                remesh=True,
                remesh_band=1,
                remesh_project=0,
                verbose=True,
            )
            glb.export(str(out_raw_glb), extension_webp=False)
        else:
            glb = converter(
                outputs["gaussian"][0],
                outputs["mesh"][0],
                simplify=0.95,
                texture_size=gpu_profile.recommended_texture_size,
            )
            glb.export(str(out_raw_glb))

    except torch.cuda.OutOfMemoryError as exc:
        unload_vram()
        raise SafehousePipelineError(
            code="GPU_OOM",
            message="GPU 記憶體（VRAM）不足，TRELLIS.2 推論中斷。建議改用 hunyuan3d_2mv 或升級至 A100。",
            retryable=True,
            details=str(exc),
        ) from exc
    except SafehousePipelineError:
        raise
    except Exception as exc:
        raise SafehousePipelineError(
            code="GENERATION_FAILED",
            message=f"TRELLIS.2 3D 生成失敗：{exc}",
            retryable=True,
            details=repr(exc),
        ) from exc
    finally:
        # 啟動 Headless Blender 前一律完整清空 VRAM
        unload_vram()

    inspect_glb_structure(out_raw_glb)
    return out_raw_glb


def resolve_blender_paths(
    blender_bin: Optional[str] = None,
    auto_rig_script: Optional[Path] = None,
    avatar_blend: Optional[Path] = None,
    avatar_glb: Optional[Path] = None,
) -> Dict[str, Any]:
    """解析 Headless Blender 執行檔、auto_rig_garment.py 與素體資產路徑。"""
    resolved_blender = (
        blender_bin
        or os.environ.get("SAFEHOUSE_BLENDER_BIN")
        or shutil.which("blender")
        or "/usr/local/bin/blender"
    )

    repo_root = Path(__file__).resolve().parent.parent
    default_blender_assets = repo_root / "blender_assets"
    colab_assets = Path("/content/safehouse_assets")

    def _pick_existing(explicit: Optional[Path], candidates: List[Path]) -> Optional[Path]:
        if explicit is not None:
            return explicit
        for c in candidates:
            if c.exists():
                return c
        return candidates[0]

    script_path = _pick_existing(
        auto_rig_script,
        [
            Path(os.environ["SAFEHOUSE_AUTORIG_SCRIPT"])
            if os.environ.get("SAFEHOUSE_AUTORIG_SCRIPT")
            else colab_assets / "auto_rig_garment.py",
            colab_assets / "auto_rig_garment.py",
            default_blender_assets / "auto_rig_garment.py",
        ],
    )
    blend_path = _pick_existing(
        avatar_blend,
        [
            Path(os.environ["SAFEHOUSE_AVATAR_BLEND"])
            if os.environ.get("SAFEHOUSE_AVATAR_BLEND")
            else colab_assets / "avatar_base.blend",
            colab_assets / "avatar_base.blend",
            default_blender_assets / "avatar_base.blend",
        ],
    )
    glb_path = _pick_existing(
        avatar_glb,
        [
            Path(os.environ["SAFEHOUSE_AVATAR_GLB"])
            if os.environ.get("SAFEHOUSE_AVATAR_GLB")
            else colab_assets / "avatar_base.glb",
            colab_assets / "avatar_base.glb",
            default_blender_assets / "avatar_base.glb",
        ],
    )

    return {
        "blender_bin": str(resolved_blender),
        "auto_rig_script": script_path,
        "avatar_blend": blend_path,
        "avatar_glb": glb_path,
    }


def query_blender_version(blender_bin: Optional[str] = None) -> str:
    """查詢環境中 Headless Blender 的版本字串（供 /api/v1/health 使用）。"""
    resolved = resolve_blender_paths(blender_bin=blender_bin)["blender_bin"]
    try:
        proc = subprocess.run(
            [resolved, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            return first_line.replace("Blender", "").strip()
    except Exception:
        pass
    return "unknown"


def run_headless_blender_autorig(
    raw_glb_path: Path,
    category: str,
    out_dir: Path,
    target_tris: int = 32000,
    texture_size: int = 1024,
    backend: Optional[str] = None,
    blender_bin: Optional[str] = None,
    auto_rig_script: Optional[Path] = None,
    avatar_blend: Optional[Path] = None,
    avatar_glb: Optional[Path] = None,
    timeout_sec: int = 300,
) -> Dict[str, Any]:
    """
    呼叫 Headless Blender 執行 auto_rig_garment.py：
    - 依服飾層級自動對齊與微調法線間隙（inner/mid/outer/bottom/shoes/accessory）
    - 減面至 25,000 ~ 40,000 tris（預設目標 32,000）並限制貼圖 <= 1024x1024
    - 轉移 53 根骨架權重與 3 組 Morph Targets（body_weight, shoulder_width, muscle_tone）
    - 計算 hideBodyParts 並寫入 glTF extras
    - 產出 standalone_garment.glb、rigged_garment.glb（皆禁用 Draco）與 meta.json
    """
    paths = resolve_blender_paths(
        blender_bin=blender_bin,
        auto_rig_script=auto_rig_script,
        avatar_blend=avatar_blend,
        avatar_glb=avatar_glb,
    )

    script_path: Path = paths["auto_rig_script"]
    blend_path: Path = paths["avatar_blend"]
    glb_path: Path = paths["avatar_glb"]
    blender_exe: str = paths["blender_bin"]

    if not script_path.exists():
        raise SafehousePipelineError(
            code="BLENDER_RIG_FAILED",
            message=f"找不到 Blender 自動綁骨腳本：{script_path}",
            retryable=False,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_standalone = out_dir / "standalone_garment.glb"
    out_rigged = out_dir / "rigged_garment.glb"
    out_meta = out_dir / "meta.json"

    cmd = [
        blender_exe,
        "--background",
        "--python-exit-code",
        "1",
        "--python",
        str(script_path),
        "--",
        "--input-glb",
        str(raw_glb_path),
        "--category",
        category,
        "--out-rigged-glb",
        str(out_rigged),
        "--out-standalone-glb",
        str(out_standalone),
        "--out-meta-json",
        str(out_meta),
        "--target-tris",
        str(int(target_tris)),
        "--texture-size",
        str(int(texture_size)),
    ]

    if backend:
        cmd.extend(["--backend", str(backend)])

    if blend_path.exists():
        cmd.extend(["--avatar-blend", str(blend_path)])
    elif glb_path.exists():
        cmd.extend(["--avatar-glb", str(glb_path)])
    else:
        raise SafehousePipelineError(
            code="BLENDER_RIG_FAILED",
            message="找不到素體基準檔 avatar_base.blend 或 avatar_base.glb，無法執行權重轉移。",
            retryable=False,
        )

    logger.info("[Blender] 執行 Headless 自動綁骨指令：%s", " ".join(cmd))
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )

    if proc.returncode != 0:
        tail_err = (proc.stderr or proc.stdout or "")[-1500:]
        raise SafehousePipelineError(
            code="BLENDER_RIG_FAILED",
            message=f"Headless Blender 自動綁骨失敗（結束碼 {proc.returncode}）。",
            retryable=False,
            details=tail_err,
        )

    if not out_rigged.exists() or not out_standalone.exists() or not out_meta.exists():
        raise SafehousePipelineError(
            code="BLENDER_RIG_FAILED",
            message="Blender 已結束但缺少預期的輸出檔案（rigged_garment.glb / standalone_garment.glb / meta.json）。",
            retryable=False,
        )

    # 雙重驗證產出的 GLB 絕對無 Draco 壓縮且含有效網格
    rigged_info = inspect_glb_structure(out_rigged)
    standalone_info = inspect_glb_structure(out_standalone)

    meta_data = json.loads(out_meta.read_text(encoding="utf-8"))
    poly_count = int(
        meta_data.get("polyCount")
        or meta_data.get("poly_count")
        or rigged_info.get("triangle_count")
        or standalone_info.get("triangle_count")
        or 0
    )
    hide_parts = list(meta_data.get("hideBodyParts") or meta_data.get("hide_body_parts") or [])

    return {
        "standalone_glb_path": out_standalone,
        "rigged_glb_path": out_rigged,
        "meta_json_path": out_meta,
        "meta_data": meta_data,
        "poly_count": poly_count,
        "hide_body_parts": hide_parts,
    }


def run_full_3d_pipeline(
    front_image_path: Path,
    back_image_path: Optional[Path],
    category: str,
    work_dir: Path,
    backend: Optional[str] = None,
    gpu_profile: Optional[GpuProfile] = None,
    blender_bin: Optional[str] = None,
) -> GenerationOutput:
    """
    執行完整單件服飾 3D 生成管線：
    1. 棚拍影像前處理（RGBA 透明底正方形 <= 1024px）
    2. Hunyuan3D-2mv 或 TRELLIS.2 生成 raw_generated.glb
    3. 徹底釋放 CUDA VRAM
    4. Headless Blender 自動綁骨、減面 (25k~40k tris)、貼圖 <= 1024、寫入 hideBodyParts
    """
    selected_backend = normalize_backend_name(backend)
    selected_category = validate_category(category)
    profile = gpu_profile or detect_gpu_profile()

    work_dir.mkdir(parents=True, exist_ok=True)
    prep_front = prepare_studio_rgba(front_image_path, work_dir / "front_rgba_1024.png", max_size=1024)
    prep_back: Optional[Path] = None
    if back_image_path is not None and back_image_path.exists():
        prep_back = prepare_studio_rgba(back_image_path, work_dir / "back_rgba_1024.png", max_size=1024)

    raw_glb = work_dir / "raw_generated.glb"

    t0 = time.perf_counter()
    if selected_backend == "hunyuan3d_2mv":
        generate_raw_mesh_hunyuan3d_2mv(prep_front, prep_back, raw_glb, profile)
    else:
        generate_raw_mesh_trellis_2(prep_front, prep_back, raw_glb, profile)
    t_gen = time.perf_counter() - t0

    # 確保啟動 Blender 前 CUDA VRAM 已歸零釋放
    unload_vram()

    t1 = time.perf_counter()
    rig_res = run_headless_blender_autorig(
        raw_glb_path=raw_glb,
        category=selected_category,
        out_dir=work_dir / "output",
        target_tris=profile.recommended_target_tris,
        texture_size=profile.recommended_texture_size,
        backend=selected_backend,
        blender_bin=blender_bin,
    )
    t_blender = time.perf_counter() - t1
    total_sec = time.perf_counter() - t0

    return GenerationOutput(
        raw_glb_path=raw_glb,
        standalone_glb_path=rig_res["standalone_glb_path"],
        rigged_glb_path=rig_res["rigged_glb_path"],
        meta_json_path=rig_res["meta_json_path"],
        poly_count=rig_res["poly_count"],
        hide_body_parts=rig_res["hide_body_parts"],
        backend=selected_backend,
        elapsed_generation_sec=round(t_gen, 2),
        elapsed_blender_sec=round(t_blender, 2),
        total_elapsed_sec=round(total_sec, 2),
    )
