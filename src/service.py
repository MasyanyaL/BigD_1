"""Сервис: конвейер в фоновом потоке + REST API.

    uvicorn src.api.app:app --host 0.0.0.0 --port 8000

Источник видео: переменная окружения CAMERA_SOURCE (или service.source / camera.source
в configuration.yaml). Для видеофайла: PowerShell  $env:CAMERA_SOURCE="datav/workers.mov"
"""
from __future__ import annotations

import logging
import threading
import time

from config import DEFAULT_CONFIG_PATH, load_config
from src.capture.camera_monitor import CameraSupervisor
from src.capture.video_capture import VideoSource, resolve_source
from src.logging.setup import setup_logging
from src.monitoring.fps import FPSMeter
from src.monitoring.state import RuntimeState
from src.monitoring.system import SystemMonitor, SystemMonitorThread
from src.pipeline.factory import PipelineBuilder

logger = logging.getLogger(__name__)


class VisionService:
    """Загружает модели, читает камеру, гонит кадры через VisionPipeline, обновляет RuntimeState."""

    def __init__(self, config: dict, builder: PipelineBuilder | None = None) -> None:
        self.config = config
        self.builder = builder or PipelineBuilder(config)
        self.service_cfg = config.get("service") or {}

        source = self.service_cfg.get("source") or config.get("camera", {}).get("source")
        self.source_value = source
        self.camera_id = config.get("camera", {}).get("id", "cam_unknown")
        self.reconnect_sec = float(config.get("camera", {}).get("reconnect_sec", 2.0))

        self.state = RuntimeState(self.camera_id, str(source or ""))
        self.pipeline = None
        self.supervisor: CameraSupervisor | None = None

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._monitor_thread = SystemMonitorThread(
            SystemMonitor("."), self.state,
            interval_sec=float(self.service_cfg.get("monitor_interval_sec", 10)),
            temp_warn_c=float(self.service_cfg.get("temp_warn_c", 85)),
            disk_warn_gb=float(self.service_cfg.get("disk_warn_gb", 1.0)),
        )

    @property
    def storage(self):
        return self.builder.storage

    # ---------- жизненный цикл ----------

    def start(self) -> None:
        self._load_models()

        self._monitor_thread = SystemMonitorThread(
            SystemMonitor("."), self.state,
            interval_sec=float(self.service_cfg.get("monitor_interval_sec", 10)),
        )
        self._monitor_thread.start()

        self._thread = threading.Thread(target=self._run, name="vision-loop", daemon=True)
        self._thread.start()
        logger.info("Сервис запущен")

    def stop(self) -> None:
        self._stop.set()
        if self._monitor_thread is not None:
            self._monitor_thread.stop()
        if self._thread is not None:
            self._thread.join(timeout=5)
        if self.supervisor is not None:
            self.supervisor.close()
        logger.info("Сервис остановлен")

    def _load_models(self) -> None:
        names = self.builder.model_names()
        statuses = {name: "loading" for name in names}
        self.state.set_models(statuses)

        try:
            self.pipeline = self.builder.pipeline()
            statuses = {name: "loaded" for name in names}
        except Exception as exc:
            # Отказоустойчивость: API остаётся доступным и честно сообщает об ошибке модели
            logger.critical("Не удалось загрузить модели: %s", exc, exc_info=True)
            statuses = {name: "error" for name in names}
            self.state.set_error(f"models: {exc}")

        self.state.set_models(statuses)

    # ---------- основной цикл ----------

    def _run(self) -> None:
        if self.pipeline is None:
            return

        try:
            video = VideoSource(resolve_source(self.source_value), reconnect_sec=self.reconnect_sec)
        except ValueError as exc:
            logger.critical("Источник видео не задан: %s", exc)
            self.state.set_error(f"source: {exc}")
            return

        try:
            video.open()
        except Exception:
            if video.is_file:
                logger.critical("Видеофайл не найден: %s", video.source)
                self.state.set_error(f"source: файл не найден {video.source}")
                return
            logger.warning("Камера недоступна при старте, будет переподключение")

        self.supervisor = CameraSupervisor(
            video, camera_id=self.camera_id, storage=self.storage, reconnect_sec=self.reconnect_sec
        )

        loop_video = bool(self.service_cfg.get("loop_video", True))
        realtime = bool(self.service_cfg.get("realtime", True))
        fps_meter = FPSMeter(window=30)
        frame_idx = 0

        while not self._stop.is_set():
            loop_started = time.perf_counter()

            try:
                t0 = time.perf_counter()
                frame = self.supervisor.read()
                capture_ms = (time.perf_counter() - t0) * 1000
            except EOFError:
                if not loop_video:
                    logger.info("Видеофайл закончился, обработка остановлена")
                    break
                self.supervisor.restart()
                self.pipeline.reset()
                frame_idx = 0
                continue

            self.state.set_camera(self.supervisor.info())

            if frame is None:
                continue

            video_fps = self.supervisor.fps
            ts = frame_idx / video_fps if (video.is_file and video_fps > 0) else time.monotonic()

            try:
                result = self.pipeline.process(frame, ts)
            except Exception:
                logger.exception("Ошибка обработки кадра")
                self.state.set_error("pipeline: ошибка обработки кадра, см. application.log")
                continue

            frame_idx += 1
            timings = dict(result.timings_ms)
            timings["capture_ms"] = capture_ms
            timings["total_ms"] += capture_ms     # Total pipeline включает чтение кадра

            self.state.update_frame(fps_meter.tick(), timings, self.pipeline.events_total)

            if realtime and video.is_file and video_fps > 0:
                sleep = 1.0 / video_fps - (time.perf_counter() - loop_started)
                if sleep > 0:
                    time.sleep(sleep)


def build_service(config_path: str | None = None) -> VisionService:
    config = load_config(config_path or DEFAULT_CONFIG_PATH)
    setup_logging(config)
    return VisionService(config)
