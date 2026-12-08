# -*- coding: utf-8 -*-
"""
Safehouse 模式 A — 即時單件 3D 生成與綁骨 FastAPI 伺服器（搭配 cloudflared 通道）。

完全對齊 E:\\AntiG_WS\\Safehouse\\schemas\\colab_api_contract.json 契約：
- GET  /api/v1/health                  （免驗證，回報 GPU / VRAM / 引擎 / Blender / 閒置倒數）
- POST /api/v1/generate-3d             （Bearer Token 驗證，multipart 上傳正背面棚拍圖）
- GET  /api/v1/jobs/{job_id}           （Bearer Token 驗證，查詢任務進度、面數、hideBodyParts、CU 估算）
- GET  /api/v1/jobs/{job_id}/download  （Bearer Token 驗證，下載 bundle ZIP 或單一 GLB）

內建 IdleWatchdog（IDLE_TIMEOUT_SEC = 300）：
只要無進行中任務且超過 5 分鐘沒有新請求或下載活動，自動呼叫 google.colab.runtime.unassign()。
"""

from __future__ import annotations

import argparse
import logging
import os
import queue
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from generator_backends import (
    DEFAULT_BACKEND,
    SUPPORTED_BACKENDS,
    SafehousePipelineError,
    configure_hf_cache,
    normalize_backend_name,
    query_blender_version,
    run_headless_blender_autorig,
    generate_raw_mesh_hunyuan3d_2mv,
    generate_raw_mesh_trellis_2,
    prepare_studio_rgba,
    unload_vram,
    validate_category,
)
from idle_watchdog import (
    IDLE_TIMEOUT_SEC,
    GpuProfile,
    IdleWatchdog,
    detect_gpu_profile,
    estimate_compute_units,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("safehouse.colab_server")


class ApiContractError(Exception):
    """符合 colab_api_contract.json errorFormat 結構的統一 API 例外。"""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        retryable: bool = False,
        details: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.retryable = retryable
        self.details = details

    def to_payload(self) -> Dict[str, Any]:
        return {
            "error": {
                "code": self.code,
                "message": self.message,
                "retryable": self.retryable,
                "details": self.details,
            }
        }


@dataclass
class JobRecord:
    """記憶體內的單件 3D 任務狀態紀錄。"""

    job_id: str
    garment_id: str
    category: str
    backend: str
    created_at: str
    work_dir: Path
    front_path: Path
    back_path: Optional[Path]
    status: str = "QUEUED"
    stage: str = "queued"
    progress_pct: int = 0
    poly_count: Optional[int] = None
    hide_body_parts: List[str] = field(default_factory=list)
    colab_compute_units: float = 0.0
    elapsed_sec: float = 0.0
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    standalone_glb_path: Optional[Path] = None
    rigged_glb_path: Optional[Path] = None
    meta_json_path: Optional[Path] = None
    bundle_zip_path: Optional[Path] = None


class ServerRuntimeState:
    """管理伺服器狀態、單 GPU 序列工作佇列、Bearer Token 與看門狗。"""

    def __init__(
        self,
        api_token: Optional[str] = None,
        default_backend: str = DEFAULT_BACKEND,
        work_root: Optional[Path] = None,
        idle_timeout_sec: int = IDLE_TIMEOUT_SEC,
        dry_run_watchdog: bool = False,
        blender_bin: Optional[str] = None,
    ) -> None:
        self.api_token = api_token or os.environ.get("SAFEHOUSE_API_TOKEN") or secrets.token_urlsafe(24)
        self.default_backend = normalize_backend_name(default_backend)
        self.work_root = work_root or Path(tempfile.gettempdir()) / "safehouse_colab_jobs"
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.blender_bin = blender_bin

        configure_hf_cache()
        self.gpu_profile: GpuProfile = detect_gpu_profile()
        self.blender_version: str = query_blender_version(blender_bin=blender_bin)

        self.watchdog = IdleWatchdog(
            timeout_sec=idle_timeout_sec,
            dry_run=dry_run_watchdog,
            on_before_disconnect=unload_vram,
        )

        self._lock = threading.Lock()
        self._jobs: Dict[str, JobRecord] = {}
        self._job_queue: queue.Queue[Optional[str]] = queue.Queue()
        self._worker_thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """啟動背景看門狗與 GPU 任務處理執行緒。"""
        self.watchdog.start()
        if self._worker_thread is None or not self._worker_thread.is_alive():
            self._worker_thread = threading.Thread(
                target=self._worker_loop,
                name="SafehouseGpuWorker",
                daemon=True,
            )
            self._worker_thread.start()

    def stop(self) -> None:
        """停止看門狗與工作執行緒。"""
        self._job_queue.put(None)
        self.watchdog.stop()

    def active_jobs_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.status in ("QUEUED", "PROCESSING"))

    def enqueue_job(self, job: JobRecord) -> None:
        with self._lock:
            self._jobs[job.job_id] = job
        self.watchdog.touch(f"enqueue:{job.job_id}")
        self._job_queue.put(job.job_id)

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def _update_job(self, job_id: str, **kwargs: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                for k, v in kwargs.items():
                    setattr(job, k, v)

    def _worker_loop(self) -> None:
        """單一執行緒循序處理 GPU 3D 生成與 Blender 綁骨，避免多工併發導致 VRAM OOM。"""
        while True:
            job_id = self._job_queue.get()
            if job_id is None:
                self._job_queue.task_done()
                break

            job = self.get_job(job_id)
            if job is None:
                self._job_queue.task_done()
                continue

            self.watchdog.mark_job_start(job_id)
            t_start = time.perf_counter()
            try:
                self._process_single_job(job, t_start)
            except SafehousePipelineError as exc:
                elapsed = round(time.perf_counter() - t_start, 2)
                cu = estimate_compute_units(elapsed, self.gpu_profile.tier)
                logger.error("[Job %s] 管線錯誤 (%s): %s", job_id, exc.code, exc.message)
                self._update_job(
                    job_id,
                    status="FAILED",
                    stage="failed",
                    progress_pct=100,
                    elapsed_sec=elapsed,
                    colab_compute_units=cu,
                    error_code=exc.code,
                    error_message=exc.message,
                )
            except Exception as exc:
                elapsed = round(time.perf_counter() - t_start, 2)
                cu = estimate_compute_units(elapsed, self.gpu_profile.tier)
                logger.exception("[Job %s] 未預期例外：%s", job_id, exc)
                self._update_job(
                    job_id,
                    status="FAILED",
                    stage="failed",
                    progress_pct=100,
                    elapsed_sec=elapsed,
                    colab_compute_units=cu,
                    error_code="GENERATION_FAILED",
                    error_message=f"Colab 推論過程發生未預期錯誤：{exc}",
                )
            finally:
                unload_vram()
                self.watchdog.mark_job_end(job_id)
                self._job_queue.task_done()

    def _process_single_job(self, job: JobRecord, t_start: float) -> None:
        """執行單件 3D 生成 + VRAM 釋放 + Headless Blender 自動綁骨 + 打包 ZIP。"""
        self._update_job(job.job_id, status="PROCESSING", stage="generating_3d", progress_pct=15)

        prep_front = prepare_studio_rgba(job.front_path, job.work_dir / "front_rgba_1024.png", max_size=1024)
        prep_back: Optional[Path] = None
        if job.back_path is not None and job.back_path.exists():
            prep_back = prepare_studio_rgba(job.back_path, job.work_dir / "back_rgba_1024.png", max_size=1024)

        raw_glb = job.work_dir / "raw_generated.glb"
        if job.backend == "hunyuan3d_2mv":
            generate_raw_mesh_hunyuan3d_2mv(prep_front, prep_back, raw_glb, self.gpu_profile)
        else:
            generate_raw_mesh_trellis_2(prep_front, prep_back, raw_glb, self.gpu_profile)

        # 啟動 Headless Blender 前強制釋放 VRAM
        unload_vram()
        self._update_job(job.job_id, stage="blender_rigging", progress_pct=65)

        rig_res = run_headless_blender_autorig(
            raw_glb_path=raw_glb,
            category=job.category,
            out_dir=job.work_dir / "output",
            target_tris=self.gpu_profile.recommended_target_tris,
            texture_size=self.gpu_profile.recommended_texture_size,
            backend=job.backend,
            blender_bin=self.blender_bin,
        )

        # 建立標準下載壓縮包（standalone_garment.glb, rigged_garment.glb, meta.json）
        bundle_zip = job.work_dir / "output" / "safehouse_3d_bundle.zip"
        with zipfile.ZipFile(bundle_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(rig_res["standalone_glb_path"], arcname="standalone_garment.glb")
            zf.write(rig_res["rigged_glb_path"], arcname="rigged_garment.glb")
            zf.write(rig_res["meta_json_path"], arcname="meta.json")

        elapsed = round(time.perf_counter() - t_start, 2)
        cu = estimate_compute_units(elapsed, self.gpu_profile.tier)

        self._update_job(
            job.job_id,
            status="READY",
            stage="done",
            progress_pct=100,
            poly_count=rig_res["poly_count"],
            hide_body_parts=rig_res["hide_body_parts"],
            colab_compute_units=cu,
            elapsed_sec=elapsed,
            error_code=None,
            error_message=None,
            standalone_glb_path=rig_res["standalone_glb_path"],
            rigged_glb_path=rig_res["rigged_glb_path"],
            meta_json_path=rig_res["meta_json_path"],
            bundle_zip_path=bundle_zip,
        )
        logger.info(
            "[Job %s] 完成！面數=%d，遮罩部位=%s，耗時=%.2fs，估算 CU=%.4f",
            job.job_id,
            rig_res["poly_count"],
            rig_res["hide_body_parts"],
            elapsed,
            cu,
        )


def _query_vram_free_gb() -> float:
    """即時查詢 GPU 剩餘可用 VRAM（GB）。"""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            free_bytes, _ = torch.cuda.mem_get_info(0)
            return round(free_bytes / (1024 ** 3), 2)
    except Exception:
        pass
    return 0.0


def create_app(state: Optional[ServerRuntimeState] = None) -> FastAPI:
    """建立 FastAPI 應用實例並註冊契約端點與統一錯誤攔截器。"""
    runtime_state = state or ServerRuntimeState()
    bearer_scheme = HTTPBearer(auto_error=False)

    app = FastAPI(
        title="Safehouse Colab 3D Generation API",
        version="1.0.0",
        description="Safehouse 戰術衣櫃 Colab 即時單件 3D 生成（Hunyuan3D-2mv / TRELLIS.2）與 Headless Blender 自動綁骨 API。",
    )
    app.state.runtime = runtime_state

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.on_event("startup")
    def _on_startup() -> None:
        runtime_state.start()

    @app.on_event("shutdown")
    def _on_shutdown() -> None:
        runtime_state.stop()

    @app.exception_handler(ApiContractError)
    async def _contract_err_handler(_: Request, exc: ApiContractError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_payload())

    @app.exception_handler(HTTPException)
    async def _http_err_handler(_: Request, exc: HTTPException) -> JSONResponse:
        code = "UNAUTHORIZED" if exc.status_code == 401 else "INVALID_REQUEST"
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": code,
                    "message": str(exc.detail or "請求處理失敗。"),
                    "retryable": exc.status_code >= 500,
                    "details": None,
                }
            },
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_err_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "INVALID_REQUEST",
                    "message": "請求參數格式驗證失敗，請檢查欄位名稱與型別。",
                    "retryable": False,
                    "details": str(exc.errors()),
                }
            },
        )

    @app.exception_handler(Exception)
    async def _unhandled_err_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("未捕捉之伺服器錯誤：%s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "GENERATION_FAILED",
                    "message": "Colab 伺服器發生內部錯誤。",
                    "retryable": True,
                    "details": repr(exc),
                }
            },
        )

    def _verify_bearer(
        credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
    ) -> str:
        if (
            credentials is None
            or credentials.scheme.lower() != "bearer"
            or not secrets.compare_digest(credentials.credentials, runtime_state.api_token)
        ):
            raise ApiContractError(
                status_code=401,
                code="UNAUTHORIZED",
                message="Bearer Token 無效或未提供，請至 Android App 設定頁面核對連線權杖。",
                retryable=False,
            )
        return credentials.credentials

    @app.get("/api/v1/health")
    async def get_health() -> Dict[str, Any]:
        """查詢 Colab GPU、VRAM、目前啟用引擎、Blender 版本與閒置斷線剩餘秒數（免驗證）。"""
        wd = runtime_state.watchdog.status_dict()
        active_cnt = runtime_state.active_jobs_count()
        return {
            "status": "busy" if active_cnt > 0 else "ok",
            "gpuName": runtime_state.gpu_profile.device_name,
            "vramTotalGb": runtime_state.gpu_profile.vram_gb,
            "vramFreeGb": _query_vram_free_gb(),
            "activeBackend": runtime_state.default_backend,
            "supportedBackends": list(SUPPORTED_BACKENDS),
            "blenderVersion": runtime_state.blender_version,
            "idleTimeoutSec": int(wd["idle_timeout_sec"]),
            "idleRemainingSec": int(round(float(wd["remaining_idle_sec"]))),
            "activeJobsCount": active_cnt,
        }

    @app.post("/api/v1/generate-3d", status_code=202)
    async def generate_3d(
        request: Request,
        _: str = Depends(_verify_bearer),
    ) -> Dict[str, Any]:
        """接收正面/背面去背棚拍 PNG，建立非同步 3D 生成與 Headless Blender 自動綁骨任務。"""
        runtime_state.watchdog.touch("api:generate-3d")
        form = await request.form()

        # 同時相容 formFieldAliases: front_studio.png / front_studio 與 back_studio.png / back_studio
        front_upload = form.get("front_studio.png") or form.get("front_studio")
        back_upload = form.get("back_studio.png") or form.get("back_studio")

        if front_upload is None or not hasattr(front_upload, "read"):
            raise ApiContractError(
                status_code=400,
                code="INVALID_REQUEST",
                message="缺少必填的正面棚拍圖檔欄位（front_studio.png 或 front_studio）。",
                retryable=False,
            )

        garment_id_raw = form.get("garment_id")
        category_raw = form.get("category")
        backend_raw = form.get("backend")

        garment_id = str(garment_id_raw or "").strip()
        if not garment_id:
            raise ApiContractError(
                status_code=400,
                code="INVALID_REQUEST",
                message="缺少必填欄位 garment_id。",
                retryable=False,
            )

        try:
            category = validate_category(str(category_raw or ""))
            chosen_backend = normalize_backend_name(
                str(backend_raw) if backend_raw else runtime_state.default_backend
            )
        except SafehousePipelineError as exc:
            raise ApiContractError(
                status_code=400,
                code=exc.code,
                message=exc.message,
                retryable=False,
                details=exc.details,
            ) from exc

        job_id = f"job_{uuid.uuid4().hex[:12]}"
        job_dir = runtime_state.work_root / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        front_path = job_dir / "front_studio.png"
        front_bytes = await front_upload.read()  # type: ignore[union-attr]
        if not front_bytes:
            raise ApiContractError(
                status_code=400,
                code="INVALID_REQUEST",
                message="上傳的 front_studio.png 檔案內容為空。",
                retryable=False,
            )
        front_path.write_bytes(front_bytes)

        back_path: Optional[Path] = None
        if back_upload is not None and hasattr(back_upload, "read"):
            back_bytes = await back_upload.read()  # type: ignore[union-attr]
            if back_bytes:
                back_path = job_dir / "back_studio.png"
                back_path.write_bytes(back_bytes)

        created_at = datetime.now(timezone.utc).isoformat()
        job = JobRecord(
            job_id=job_id,
            garment_id=garment_id,
            category=category,
            backend=chosen_backend,
            created_at=created_at,
            work_dir=job_dir,
            front_path=front_path,
            back_path=back_path,
        )
        runtime_state.enqueue_job(job)

        return {
            "job_id": job_id,
            "garment_id": garment_id,
            "status": "QUEUED",
            "backend": chosen_backend,
            "created_at": created_at,
        }

    @app.get("/api/v1/jobs/{job_id}")
    async def get_job_status(
        job_id: str,
        _: str = Depends(_verify_bearer),
    ) -> Dict[str, Any]:
        """查詢指定任務之處理進度、面數、hideBodyParts 與 Colab Compute Units 估算。"""
        job = runtime_state.get_job(job_id)
        if job is None:
            raise ApiContractError(
                status_code=404,
                code="JOB_NOT_FOUND",
                message=f"找不到指定的 3D 任務編號：{job_id}",
                retryable=False,
            )

        if job.status in ("QUEUED", "PROCESSING"):
            runtime_state.watchdog.touch(f"poll:{job_id}")

        return {
            "job_id": job.job_id,
            "garment_id": job.garment_id,
            "status": job.status,
            "stage": job.stage,
            "progress_pct": job.progress_pct,
            "backend": job.backend,
            "poly_count": job.poly_count,
            "hide_body_parts": job.hide_body_parts,
            "colab_compute_units": job.colab_compute_units,
            "elapsed_sec": job.elapsed_sec,
            "error_code": job.error_code,
            "error_message": job.error_message,
            "download_url": f"/api/v1/jobs/{job.job_id}/download" if job.status == "READY" else None,
        }

    @app.get("/api/v1/jobs/{job_id}/download")
    async def download_job_result(
        job_id: str,
        artifact: str = Query(default="bundle"),
        _: str = Depends(_verify_bearer),
    ):
        """下載已完成任務的 3D 成果（bundle ZIP、rigged GLB 或 standalone GLB）。"""
        runtime_state.watchdog.touch(f"download:{job_id}")
        job = runtime_state.get_job(job_id)
        if job is None:
            raise ApiContractError(
                status_code=404,
                code="JOB_NOT_FOUND",
                message=f"找不到指定的 3D 任務編號：{job_id}",
                retryable=False,
            )

        if job.status != "READY":
            raise ApiContractError(
                status_code=409,
                code="JOB_NOT_READY",
                message=f"任務 {job_id} 目前狀態為 {job.status}，尚未完成無法下載。",
                retryable=job.status in ("QUEUED", "PROCESSING"),
            )

        artifact_key = artifact.strip().lower()
        if artifact_key == "bundle":
            if not job.bundle_zip_path or not job.bundle_zip_path.exists():
                raise ApiContractError(
                    status_code=404,
                    code="JOB_NOT_FOUND",
                    message="找不到任務產出的 ZIP 壓縮套件。",
                    retryable=False,
                )
            return FileResponse(
                path=str(job.bundle_zip_path),
                media_type="application/zip",
                filename=f"{job.garment_id}_{job.job_id}_3d.zip",
            )
        if artifact_key == "rigged":
            if not job.rigged_glb_path or not job.rigged_glb_path.exists():
                raise ApiContractError(
                    status_code=404,
                    code="JOB_NOT_FOUND",
                    message="找不到 rigged_garment.glb 檔案。",
                    retryable=False,
                )
            return FileResponse(
                path=str(job.rigged_glb_path),
                media_type="model/gltf-binary",
                filename="rigged_garment.glb",
            )
        if artifact_key == "standalone":
            if not job.standalone_glb_path or not job.standalone_glb_path.exists():
                raise ApiContractError(
                    status_code=404,
                    code="JOB_NOT_FOUND",
                    message="找不到 standalone_garment.glb 檔案。",
                    retryable=False,
                )
            return FileResponse(
                path=str(job.standalone_glb_path),
                media_type="model/gltf-binary",
                filename="standalone_garment.glb",
            )

        raise ApiContractError(
            status_code=400,
            code="INVALID_REQUEST",
            message=f"不支援的 artifact 參數：{artifact}。僅允許 bundle、rigged 或 standalone。",
            retryable=False,
        )

    return app


def start_cloudflared_tunnel(port: int = 8000, timeout_sec: int = 30) -> Tuple[subprocess.Popen, str]:
    """
    建立公網加密 HTTPS 通道轉發本機 FastAPI 連接埠：
    1. cloudflared (--protocol http2) -> *.trycloudflare.com
    2. localhost.run (SSH)            -> *.lhr.life
    3. serveo.net (SSH)               -> *.serveo.net / *.serveousercontent.com
    4. pinggy.io (SSH port 443)       -> *.pinggy.link
    若某個通道在 Colab 容器遭阻擋或限流，會立即自動切換下一組，並保留診斷紀錄。
    """
    cloudflared_bin = shutil.which("cloudflared") or "/usr/local/bin/cloudflared"
    ssh_bin = shutil.which("ssh")

    providers: List[Tuple[str, List[str], re.Pattern[str], float]] = []
    if Path(cloudflared_bin).exists() or shutil.which("cloudflared"):
        providers.append(
            (
                "cloudflared (HTTP/2)",
                [cloudflared_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--protocol", "http2", "--no-autoupdate"],
                re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com"),
                float(min(timeout_sec, 18)),
            )
        )
    if ssh_bin:
        ssh_common = [
            ssh_bin,
            "-T",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ExitOnForwardFailure=yes",
        ]
        providers.append(
            (
                "localhost.run",
                ssh_common + ["-R", f"80:127.0.0.1:{port}", "nokey@localhost.run"],
                re.compile(r"https://[a-zA-Z0-9-]+\.lhr\.life"),
                18.0,
            )
        )
        providers.append(
            (
                "serveo.net",
                ssh_common + ["-R", f"80:127.0.0.1:{port}", "serveo.net"],
                re.compile(r"https://[a-zA-Z0-9-]+\.(?:serveo\.net|serveousercontent\.com)"),
                18.0,
            )
        )
        providers.append(
            (
                "pinggy.io (443)",
                ssh_common + ["-p", "443", "-R", f"0:127.0.0.1:{port}", "a.pinggy.io"],
                re.compile(r"https://[a-zA-Z0-9-]+\.(?:a\.free\.pinggy\.link|free\.pinggy\.link|pinggy\.link)"),
                18.0,
            )
        )

    failure_summaries: List[str] = []

    for provider_name, cmd, url_pattern, attempt_timeout in providers:
        print(f"[Tunnel] 嘗試建立 {provider_name} 加密通道...", flush=True)
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except Exception as exc:
            msg = f"{provider_name}: 無法啟動程序 ({exc})"
            failure_summaries.append(msg)
            print(f"[Tunnel] {msg}", flush=True)
            continue

        line_queue: "queue.Queue[Optional[str]]" = queue.Queue()
        captured_event = threading.Event()

        def _pump_and_drain(pipe: Any, q: "queue.Queue[Optional[str]]", done_flag: threading.Event) -> None:
            try:
                for line in iter(pipe.readline, ""):
                    if not done_flag.is_set():
                        q.put(line)
            except Exception:
                pass
            finally:
                if not done_flag.is_set():
                    q.put(None)

        if proc.stdout is not None:
            threading.Thread(
                target=_pump_and_drain,
                args=(proc.stdout, line_queue, captured_event),
                name=f"safehouse-tunnel-{provider_name}",
                daemon=True,
            ).start()

        captured_url = ""
        recent_logs: List[str] = []
        deadline = time.monotonic() + attempt_timeout

        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            try:
                line = line_queue.get(timeout=min(0.5, remaining))
            except queue.Empty:
                if proc.poll() is not None and line_queue.empty():
                    break
                continue

            if line is None:
                break
            stripped = line.strip()
            if stripped:
                recent_logs.append(stripped)
                if len(recent_logs) > 6:
                    recent_logs.pop(0)

            match = url_pattern.search(line)
            if match:
                captured_url = match.group(0)
                break

        if captured_url:
            captured_event.set()
            print(f"[Tunnel] 已透過 {provider_name} 建立加密 HTTPS 通道：{captured_url}", flush=True)
            return proc, captured_url

        captured_event.set()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except Exception:
                proc.kill()
        tail_diag = " | ".join(recent_logs[-3:]) if recent_logs else f"exit={proc.poll()}"
        summary = f"{provider_name} 失敗 ({tail_diag})"
        failure_summaries.append(summary)
        print(f"[Tunnel] {summary}", flush=True)

    joined = "; ".join(failure_summaries) if failure_summaries else "找不到可用通道工具"
    raise RuntimeError(f"所有公網 HTTPS 通道皆建立失敗，請檢查 Colab 網路連線後再試。細節：{joined}")


def print_android_connection_banner(tunnel_url: str, token: str, backend: str, gpu_profile: GpuProfile) -> None:
    """於 Colab 輸出面板列印可直接複製貼入 Android App 設定頁面的連線區塊。"""
    banner = f"""
====================================================================
  SAFEHOUSE 模式 A — COLAB 3D 即時伺服器已就緒（請貼入 Android App 設定）
====================================================================
GPU 等級          : {gpu_profile.device_name} ({gpu_profile.vram_gb} GB VRAM, Tier={gpu_profile.tier})
預設 3D 引擎      : {backend}
閒置保護機制      : 無活動超過 {IDLE_TIMEOUT_SEC} 秒將自動釋放 Colab 算力
--------------------------------------------------------------------
[複製貼上區塊 — Android App「Colab 3D 連線設定」]
Endpoint URL : {tunnel_url}
Bearer Token : {token}
Health Check : {tunnel_url}/api/v1/health
====================================================================
"""
    print(banner, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Safehouse Colab 即時單件 3D 生成 FastAPI 伺服器")
    parser.add_argument("--host", default="0.0.0.0", help="監聽位址（預設 0.0.0.0）")
    parser.add_argument("--port", type=int, default=8000, help="監聽連接埠（預設 8000）")
    parser.add_argument("--backend", default=DEFAULT_BACKEND, choices=list(SUPPORTED_BACKENDS), help="預設 3D 生成引擎")
    parser.add_argument("--token", default=None, help="Bearer 驗證權杖（未指定時自動產生隨機安全權杖）")
    parser.add_argument("--idle-timeout", type=int, default=IDLE_TIMEOUT_SEC, help="閒置自動斷線秒數（預設 300）")
    parser.add_argument("--dry-run-watchdog", action="store_true", help="本機測試模式：觸發閒置逾時時僅記錄而不呼叫 Colab 斷線")
    parser.add_argument("--with-cloudflared", action="store_true", help="自動啟動 cloudflared quick tunnel 並印出公網連線資訊")
    args = parser.parse_args()

    import uvicorn  # type: ignore

    state = ServerRuntimeState(
        api_token=args.token,
        default_backend=args.backend,
        idle_timeout_sec=args.idle_timeout,
        dry_run_watchdog=args.dry_run_watchdog,
    )
    app = create_app(state)

    tunnel_proc = None
    if args.with_cloudflared:
        tunnel_proc, tunnel_url = start_cloudflared_tunnel(port=args.port)
        print_android_connection_banner(tunnel_url, state.api_token, state.default_backend, state.gpu_profile)
    else:
        print_android_connection_banner(f"http://127.0.0.1:{args.port}", state.api_token, state.default_backend, state.gpu_profile)

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        if tunnel_proc is not None:
            tunnel_proc.terminate()


if __name__ == "__main__":
    main()
