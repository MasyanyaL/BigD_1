from __future__ import annotations

import re
import threading
import time

from src.monitoring.benchmark import LatencyStats

_CREDENTIALS = re.compile(r"(://)[^@/\s]+@")


def mask_source(source) -> str:
    """rtsp://user:password@host/... -> rtsp://***@host/... (пароли не должны попадать в API/логи)."""
    return _CREDENTIALS.sub(r"\1***@", str(source))


class RuntimeState:
    """
    Потокобезопасное состояние работающего сервиса. Конвейер (поток обработки) пишет,
    REST API (потоки uvicorn) читает. Здесь только лёгкие данные — события лежат на диске.
    """

    def __init__(self, camera_id: str = "cam_unknown", source: str = "") -> None:
        self._lock = threading.Lock()
        self.started_at = time.time()
        self.camera: dict = {
            "camera_id": camera_id, "status": "connecting",
            "source": mask_source(source), "failed_attempts": 0,
            "reconnects": 0, "last_error": None,
        }
        self.models: dict[str, str] = {}
        self.fps = 0.0
        self.frames = 0
        self.events_total = 0
        self.last_frame_at: float | None = None
        self.last_error: str | None = None
        self.system: dict = {}
        self.latency = LatencyStats(window=2000)

    # ---------- запись (поток конвейера) ----------

    def set_models(self, statuses: dict[str, str]) -> None:
        with self._lock:
            self.models = dict(statuses)

    def set_camera(self, info: dict) -> None:
        with self._lock:
            self.camera.update(info)

    def set_error(self, text: str | None) -> None:
        with self._lock:
            self.last_error = text

    def set_system(self, snapshot: dict) -> None:
        with self._lock:
            self.system = dict(snapshot)

    def update_frame(self, fps: float, timings_ms: dict[str, float], events_total: int) -> None:
        with self._lock:
            self.fps = fps
            self.frames += 1
            self.events_total = events_total
            self.last_frame_at = time.time()
            self.latency.add(timings_ms)

    # ---------- чтение (потоки API) ----------

    def model_summary(self) -> str:
        if not self.models:
            return "loading"
        values = set(self.models.values())
        if values == {"loaded"}:
            return "loaded"
        return "error" if "error" in values else "loading"

    def snapshot(self) -> dict:
        with self._lock:
            total = self.latency.summary().get("total_ms", {})
            age = None if self.last_frame_at is None else round(time.time() - self.last_frame_at, 2)
            return {
                "camera": self.camera["status"],
                "fps": round(self.fps, 2),
                "model": self.model_summary(),
                "models": dict(self.models),
                "frames": self.frames,
                "events_total": self.events_total,
                "latency_ms": {"avg": total.get("avg"), "p95": total.get("p95")},
                "last_frame_age_sec": age,
                "uptime_sec": round(time.time() - self.started_at, 1),
                "last_error": self.last_error,
            }

    def cameras(self) -> list[dict]:
        with self._lock:
            return [dict(self.camera)]

    def metrics(self) -> dict:
        with self._lock:
            return {
                "latency_ms": self.latency.summary(),
                "system": dict(self.system),
                "fps": round(self.fps, 2),
            }
