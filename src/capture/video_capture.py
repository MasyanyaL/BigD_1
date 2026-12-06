from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import cv2

from src.capture.utils import mask_source

logger = logging.getLogger(__name__)

# RTSP по TCP: меньше потерь пакетов и «рассыпанной» картинки, чем по UDP
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

_STREAM_PREFIXES = ("rtsp://", "rtsps://", "http://", "https://")


def resolve_source(value: str | int | None) -> str | int:
    """
    Приводит источник к виду, понятному OpenCV:
    "0" -> 0 (USB-камера), "rtsp://..." и пути к файлам остаются строкой.
    """
    if isinstance(value, int):
        return value

    text = "" if value is None else str(value).strip()

    if not text:
        raise ValueError("Источник видео не задан")

    return int(text) if text.isdigit() else text


class VideoSource:
    def __init__(self, source: str | int, reconnect_sec: float = 2.0) -> None:
        if reconnect_sec < 0:
            raise ValueError("reconnect_sec не может быть отрицательным")

        self.source = source
        self.reconnect_sec = reconnect_sec
        self.cap: cv2.VideoCapture | None = None

    @property
    def is_file(self) -> bool:
        """Видеофайл (конец файла = EOF), а не камера / сетевой поток."""
        return isinstance(self.source, str) and not self.source.lower().startswith(_STREAM_PREFIXES)

    @property
    def fps(self) -> float:
        if self.cap is None:
            return 0.0
        value = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return value if value > 0 else 0.0

    @property
    def frame_count(self) -> int:
        if self.cap is None or not self.is_file:
            return 0
        return max(0, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))

    def open(self) -> None:
        self.close()

        if self.is_file and not Path(self.source).is_file():
            raise FileNotFoundError(f"Видеофайл не найден: {self.source}")

        self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            self.close()
            raise RuntimeError(f"Не удалось открыть источник видео: {mask_source(self.source)}")

        if not self.is_file:
            # Буфер в 1 кадр: иначе при медленном конвейере копится многосекундная задержка
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        logger.info("Источник видео открыт: %s", mask_source(self.source))

    def restart(self) -> None:
        self.open()

    def read(self):
        """Возвращает кадр. EOFError — файл закончился."""
        if self.cap is None or not self.cap.isOpened():
            self.open()

        assert self.cap is not None
        ok, frame = self.cap.read()

        if ok and frame is not None:
            return frame

        if self.is_file:
            raise EOFError(f"Воспроизведение завершено: {self.source}")

        logger.warning("Не удалось получить кадр. Переподключение к %s", mask_source(self.source))
        time.sleep(self.reconnect_sec)
        self.open()

        assert self.cap is not None
        ok, frame = self.cap.read()

        if not ok or frame is None:
            raise RuntimeError(
                f"Видеопоток недоступен после переподключения: {mask_source(self.source)}"
            )

        return frame

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            logger.info("Источник видео закрыт: %s", mask_source(self.source))