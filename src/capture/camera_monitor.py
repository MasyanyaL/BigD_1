from __future__ import annotations

import logging
import time
from collections import deque
from datetime import datetime

from src.events.storage import NullStorage, make_event
from src.capture.utils import mask_source

logger = logging.getLogger(__name__)

STATUS_CONNECTING = "connecting"
STATUS_CONNECTED = "connected"
STATUS_LOST = "lost"


class CameraSupervisor:
    """
    Обёртка над VideoSource: следит за состоянием камеры и формирует события
    camera_stream_lost / camera_stream_restored.

    read() возвращает кадр или None (нет сигнала, идёт переподключение).
    EOFError (конец видеофайла) пробрасывается наружу как есть.
    Остальные атрибуты (fps, is_file, frame_count, restart, close, source)
    берутся у вложенного VideoSource.

    Цепочка из методички: Detection -> Logging -> Recovery -> Notification.
    """

    def __init__(
        self,
        video,
        camera_id: str = "cam_unknown",
        storage=None,
        reconnect_sec: float | None = None,
        sleep=time.sleep,
        clock=time.monotonic,
    ) -> None:
        self.video = video
        self.camera_id = camera_id
        self.storage = storage if storage is not None else NullStorage()
        self.reconnect_sec = (
            float(reconnect_sec) if reconnect_sec is not None
            else float(getattr(video, "reconnect_sec", 2.0))
        )
        self._sleep = sleep
        self._clock = clock

        self.status = STATUS_CONNECTING
        self.lost_since: float | None = None
        self.failed_attempts = 0
        self.reconnects = 0
        self.last_error: str | None = None
        self._outage_until = 0.0
        self._last_frame = None

        # Для панели демонстрации
        self.recent_events: deque[dict] = deque(maxlen=8)
        self.events_total = 0

    def __getattr__(self, name: str):
        # Вызывается только если атрибута нет у самого супервайзера
        if name == "video":
            raise AttributeError(name)
        return getattr(self.video, name)

    # ---------- чтение ----------

    def simulate_outage(self, seconds: float) -> None:
        """Безопасная лабораторная имитация обрыва (клавиша X в демо)."""
        self._outage_until = self._clock() + seconds
        logger.warning("Имитация потери видеопотока на %.1f с", seconds)

    def read(self):
        started = self._clock()

        try:
            if started < self._outage_until:
                raise RuntimeError("simulated outage")
            frame = self.video.read()
        except EOFError:
            raise
        except Exception as exc:  # RuntimeError, FileNotFoundError, cv2.error ...
            self._on_failure(exc)
            remaining = self.reconnect_sec - (self._clock() - started)
            if remaining > 0:
                self._sleep(remaining)
            return None

        self._on_success(frame)
        self._last_frame = frame
        return frame

    # ---------- переходы состояния ----------

    def _on_failure(self, exc: Exception) -> None:
        self.last_error = mask_source(f"{type(exc).__name__}: {exc}")
        self.last_error = f"{type(exc).__name__}: {exc}"

        if self.status != STATUS_LOST:
            self.status = STATUS_LOST
            self.lost_since = self._clock()
            logger.error("Потеряно соединение с камерой %s: %s", self.camera_id, self.last_error)
            self._emit("camera_stream_lost", self._last_frame, {
                "source": mask_source(getattr(self.video, "source", "")),
                "error": self.last_error,
            })
        else:
            logger.warning(
                "Камера %s всё ещё недоступна (попытка %d): %s",
                self.camera_id, self.failed_attempts, self.last_error,
            )

    def _on_success(self, frame) -> None:
        if self.status == STATUS_LOST:
            now = self._clock()
            downtime = now - self.lost_since if self.lost_since is not None else 0.0
            self.reconnects += 1
            logger.warning(
                "Соединение с камерой %s восстановлено, простой %.1f с", self.camera_id, downtime
            )
            self._emit("camera_stream_restored", frame, {
                "source": mask_source(getattr(self.video, "source", "")),
                "downtime_sec": round(downtime, 3),
                "failed_attempts": self.failed_attempts,
            })
            self.failed_attempts = 0
            self.lost_since = None

        self.status = STATUS_CONNECTED

    def _emit(self, event_type: str, frame, details: dict) -> None:
        event = make_event(
            event_type=event_type,
            camera_id=self.camera_id,
            track_id=None,
            confidence=1.0,
            bbox=None,
            point=None,
            details=details,
        )
        self.events_total += 1
        self.recent_events.append({"time": datetime.now(), "type": event_type, "track_id": None})

        try:
            self.storage.save(event, frame=frame)
        except Exception:
            logger.exception("Не удалось сохранить событие %s", event_type)

    def info(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "status": self.status,
            "failed_attempts": self.failed_attempts,
            "reconnects": self.reconnects,
            "last_error": self.last_error,
        }
