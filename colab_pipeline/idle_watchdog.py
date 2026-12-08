# -*- coding: utf-8 -*-
"""
Safehouse Colab 閒置自動斷線看門狗與算力單元（Compute Units）估算模組。

核心職責：
1. 硬性保護 Google Colab 算力額度：預設 IDLE_TIMEOUT_SEC = 300（5 分鐘）。
   當系統處於閒置（無執行中任務且超過 300 秒無 API/佇列活動）或批次佇列全數完成時，
   自動呼叫 google.colab.runtime.unassign() 釋放 GPU 執行階段。
2. 偵測 GPU 等級（L4 22.5GB / A100 40GB / A100 80GB / T4 / V100），
   提供自動調校參數（八叉樹解析度、推論步數、貼圖上限）與 colabComputeUnits 消耗估算。
"""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Callable, Dict, Optional

logger = logging.getLogger("safehouse.idle_watchdog")

# 硬性規定：閒置逾時秒數（5 分鐘 = 300 秒）
IDLE_TIMEOUT_SEC: int = 300

# Google Colab 各等級 GPU 每小時估算消耗之 Compute Units（參考官方費率區間）
GPU_COMPUTE_UNIT_RATES_PER_HOUR: Dict[str, float] = {
    "A100_80GB": 13.08,
    "A100_40GB": 11.77,
    "L4": 4.82,
    "V100": 5.36,
    "T4": 1.96,
    "CPU": 0.0,
    "UNKNOWN": 4.82,
}


@dataclass(frozen=True)
class GpuProfile:
    """GPU 硬體規格與自動調校建議設定。"""

    tier: str
    device_name: str
    vram_gb: float
    cu_per_hour: float
    recommended_octree_resolution: int
    recommended_num_steps: int
    recommended_texture_size: int
    recommended_target_tris: int
    max_concurrent_jobs: int

    def to_dict(self) -> Dict[str, object]:
        """轉換為可序列化字典。"""
        return asdict(self)


def _classify_gpu_tier(device_name: str, vram_gb: float) -> str:
    """依據 GPU 名稱與 VRAM 容量分類為標準等級代碼。"""
    upper = (device_name or "").upper()
    if "A100" in upper:
        return "A100_80GB" if vram_gb >= 60.0 else "A100_40GB"
    if "L4" in upper:
        return "L4"
    if "V100" in upper:
        return "V100"
    if "T4" in upper:
        return "T4"
    if vram_gb <= 0.1 or not upper:
        return "CPU"
    return "UNKNOWN"


def detect_gpu_profile() -> GpuProfile:
    """偵測目前執行環境的 GPU 型號、VRAM 容量，並計算 L4 / A100 自動調校建議。"""
    device_name = ""
    vram_gb = 0.0

    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            device_name = str(props.name)
            vram_gb = round(props.total_memory / (1024 ** 3), 2)
    except Exception:
        # 若無 PyTorch 或尚未載入，改以 nvidia-smi 探測
        pass

    if not device_name:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                if len(parts) >= 2:
                    device_name = parts[0]
                    vram_gb = round(float(parts[1]) / 1024.0, 2)
        except Exception:
            pass

    tier = _classify_gpu_tier(device_name, vram_gb)
    cu_rate = GPU_COMPUTE_UNIT_RATES_PER_HOUR.get(tier, 4.82)

    # 依據 L4 (22.5GB) 與 A100 (40GB~80GB) 自動最佳化生成解析度與步數
    if tier in ("A100_80GB", "A100_40GB"):
        octree_res = 384
        num_steps = 50
    elif tier == "L4":
        octree_res = 256
        num_steps = 30
    else:
        octree_res = 256
        num_steps = 25

    return GpuProfile(
        tier=tier,
        device_name=device_name or "CPU (無獨立 GPU)",
        vram_gb=vram_gb,
        cu_per_hour=cu_rate,
        recommended_octree_resolution=octree_res,
        recommended_num_steps=num_steps,
        recommended_texture_size=1024,
        recommended_target_tris=32000,
        max_concurrent_jobs=1,
    )


def estimate_compute_units(elapsed_gpu_sec: float, gpu_tier: str) -> float:
    """依據實際 GPU 耗時（秒）與 GPU 等級估算消耗的 Colab Compute Units。"""
    if elapsed_gpu_sec <= 0:
        return 0.0
    rate = GPU_COMPUTE_UNIT_RATES_PER_HOUR.get(
        gpu_tier, GPU_COMPUTE_UNIT_RATES_PER_HOUR["UNKNOWN"]
    )
    units = (float(elapsed_gpu_sec) / 3600.0) * rate
    return round(units, 4)


def unassign_colab_runtime(reason: str) -> bool:
    """
    安全終止並釋放 Google Colab 執行階段（呼叫 google.colab.runtime.unassign()）。

    回傳值：
        True：已成功呼叫 google.colab.runtime.unassign()。
        False：目前非 Google Colab 環境或呼叫失敗（於本機測試時不會崩潰）。
    """
    logger.warning("[IdleWatchdog] 準備中斷並釋放 Colab GPU 執行階段，原因：%s", reason)
    try:
        from google.colab import runtime  # type: ignore

        runtime.unassign()
        logger.info("[IdleWatchdog] 已呼叫 google.colab.runtime.unassign()。")
        return True
    except ImportError:
        logger.info(
            "[IdleWatchdog] 偵測到非 Google Colab 環境（略過 runtime.unassign），原因：%s",
            reason,
        )
        return False
    except Exception as exc:
        logger.error("[IdleWatchdog] 呼叫 runtime.unassign() 發生例外：%s", exc)
        return False


class IdleWatchdog:
    """
    執行緒安全的 Colab 閒置自動斷線看門狗。

    特性：
    - 預設閒置超過 IDLE_TIMEOUT_SEC (300 秒) 即自動釋放執行階段。
    - 支援 mark_job_start() / mark_job_end()，確保 3D 生成或 Blender 綁骨期間不會中途斷線。
    - 支援即時查詢剩餘閒置秒數與活動時間戳記，供 FastAPI /health 端點回報遙測狀態。
    """

    def __init__(
        self,
        timeout_sec: int = IDLE_TIMEOUT_SEC,
        check_interval_sec: float = 10.0,
        on_before_disconnect: Optional[Callable[[], None]] = None,
        dry_run: bool = False,
    ) -> None:
        self.timeout_sec = max(1, int(timeout_sec))
        self.check_interval_sec = max(0.5, float(check_interval_sec))
        self.on_before_disconnect = on_before_disconnect
        self.dry_run = dry_run

        self._lock = threading.Lock()
        self._last_activity_mono: float = time.monotonic()
        self._last_activity_iso: str = datetime.now(timezone.utc).isoformat()
        self._active_jobs: int = 0
        self._triggered: bool = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def touch(self, event: str = "activity") -> None:
        """更新最後活動時間戳記，重設 300 秒閒置倒數。"""
        with self._lock:
            self._last_activity_mono = time.monotonic()
            self._last_activity_iso = datetime.now(timezone.utc).isoformat()
        logger.debug("[IdleWatchdog] 重設閒置計時器（事件：%s）", event)

    def mark_job_start(self, job_id: str = "") -> None:
        """標記任務開始，避免長耗時推論過程中被誤判為閒置。"""
        with self._lock:
            self._active_jobs += 1
            self._last_activity_mono = time.monotonic()
            self._last_activity_iso = datetime.now(timezone.utc).isoformat()
        logger.info("[IdleWatchdog] 任務開始：%s（進行中任務數：%d）", job_id, self._active_jobs)

    def mark_job_end(self, job_id: str = "") -> None:
        """標記任務結束，並從此刻起重新計算閒置時間。"""
        with self._lock:
            self._active_jobs = max(0, self._active_jobs - 1)
            self._last_activity_mono = time.monotonic()
            self._last_activity_iso = datetime.now(timezone.utc).isoformat()
        logger.info("[IdleWatchdog] 任務結束：%s（進行中任務數：%d）", job_id, self._active_jobs)

    def idle_elapsed_sec(self) -> float:
        """取得目前已閒置的秒數（若有進行中任務則回傳 0.0）。"""
        with self._lock:
            if self._active_jobs > 0:
                return 0.0
            return max(0.0, time.monotonic() - self._last_activity_mono)

    def remaining_idle_sec(self) -> float:
        """取得距離自動斷線的剩餘秒數。"""
        elapsed = self.idle_elapsed_sec()
        return max(0.0, float(self.timeout_sec) - elapsed)

    def status_dict(self) -> Dict[str, object]:
        """回傳看門狗目前狀態字典，便於 /health 端點輸出遙測資訊。"""
        with self._lock:
            active = self._active_jobs
            last_iso = self._last_activity_iso
            triggered = self._triggered
            elapsed = 0.0 if active > 0 else max(0.0, time.monotonic() - self._last_activity_mono)
        return {
            "idle_timeout_sec": self.timeout_sec,
            "idle_elapsed_sec": round(elapsed, 1),
            "remaining_idle_sec": round(max(0.0, self.timeout_sec - elapsed), 1),
            "active_jobs": active,
            "last_activity_utc": last_iso,
            "disconnect_triggered": triggered,
        }

    def start(self) -> None:
        """啟動背景看門狗監控執行緒。"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._monitor_loop,
            name="SafehouseIdleWatchdog",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "[IdleWatchdog] 已啟動背景監控執行緒，閒置逾時設定為 %d 秒。",
            self.timeout_sec,
        )

    def stop(self) -> None:
        """停止背景看門狗監控執行緒（僅結束監控，不會中斷 Colab）。"""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def trigger_disconnect_now(self, reason: str) -> bool:
        """立即執行斷線前清理並釋放 Colab 執行階段（例如 Mode B 批次佇列完成時）。"""
        with self._lock:
            if self._triggered:
                return False
            self._triggered = True

        if self.on_before_disconnect is not None:
            try:
                self.on_before_disconnect()
            except Exception as exc:
                logger.error("[IdleWatchdog] 斷線前清理回呼失敗：%s", exc)

        self._stop_event.set()
        if self.dry_run:
            logger.warning("[IdleWatchdog][DryRun] 模擬觸發自動斷線，原因：%s", reason)
            return False
        return unassign_colab_runtime(reason)

    def _monitor_loop(self) -> None:
        """背景迴圈：定期檢查閒置時間是否超過 IDLE_TIMEOUT_SEC。"""
        while not self._stop_event.wait(timeout=self.check_interval_sec):
            with self._lock:
                if self._triggered or self._active_jobs > 0:
                    continue
                elapsed = time.monotonic() - self._last_activity_mono
            if elapsed >= self.timeout_sec:
                self.trigger_disconnect_now(
                    f"已連續閒置 {elapsed:.0f} 秒（超過上限 {self.timeout_sec} 秒）"
                )
                break
