"""GATE 1: видеопоток, FPS, потеря и восстановление камеры.

    python -m src.capture.video_demo --source datav/workers.mov
    python -m src.capture.video_demo --source rtsp://127.0.0.1:8554/cam

Клавиши: X - имитация обрыва на 5 с, Q - выход.
События camera_stream_lost / camera_stream_restored пишутся в events/, ошибки - в logs/camera_errors.log.
"""
from __future__ import annotations

import argparse
import logging
import time

import cv2
import numpy as np

from config import DEFAULT_CONFIG_PATH, load_config
from src.capture.camera_monitor import CameraSupervisor
from src.capture.utils import mask_source
from src.capture.video_capture import VideoSource, resolve_source
from src.events.storage import EventStorage
from src.logging.setup import setup_logging
from src.monitoring.fps import FPSMeter

logger = logging.getLogger(__name__)
WINDOW = "Industrial Vision - Video"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Видеопоток, FPS, reconnect")
    parser.add_argument("--source", default=None, help="файл, rtsp:// или индекс камеры (иначе camera.source)")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--once", action="store_true", help="не зацикливать видеофайл")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    setup_logging(config)

    camera_cfg = config.get("camera", {})
    storage_cfg = config.get("storage", {})
    reconnect = float(camera_cfg.get("reconnect_sec", 2.0))

    video = VideoSource(resolve_source(args.source or camera_cfg.get("source")), reconnect_sec=reconnect)
    storage = EventStorage(
        root=storage_cfg.get("root", "events"),
        retention_days=int(storage_cfg.get("retention_days", 30)),
    )

    try:
        video.open()
    except Exception:
        if video.is_file:
            raise
        logger.warning("Камера недоступна при старте, будет переподключение")

    camera = CameraSupervisor(
        video, camera_id=camera_cfg.get("id", "cam_01"), storage=storage, reconnect_sec=reconnect
    )
    fps_meter = FPSMeter(window=30)
    last_shape = (480, 854, 3)
    last_log = time.time()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1000, 600)

    try:
        while True:
            started = time.perf_counter()

            try:
                frame = camera.read()
            except EOFError:
                if args.once:
                    logger.info("Воспроизведение видео завершено")
                    break
                camera.restart()
                continue

            if frame is None:
                frame = np.zeros(last_shape, np.uint8)
                cv2.putText(frame, "NO SIGNAL - reconnecting...", (30, last_shape[0] // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, f"Camera: {camera.status}  attempts: {camera.failed_attempts}", (30, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            else:
                last_shape = frame.shape
                fps = fps_meter.tick()
                cv2.putText(frame, f"FPS: {fps:.2f}  Camera: {camera.status}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
                if time.time() - last_log >= 5.0:
                    logger.info("FPS конвейера: %.2f, источник: %s", fps, mask_source(video.source))
                    last_log = time.time()

            cv2.imshow(WINDOW, frame)

            wait_ms = 1
            if video.is_file and camera.fps > 0:
                wait_ms = max(1, int((1.0 / camera.fps - (time.perf_counter() - started)) * 1000))

            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("x"):
                camera.simulate_outage(5.0)
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
