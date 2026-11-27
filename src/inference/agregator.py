from __future__ import annotations

import logging
import time

from src.inference.types import Detection

logger = logging.getLogger(__name__)


class DetectionAggregator:
    """
    Последовательно прогоняет кадр через все подключённые модели
    и объединяет результаты в один список Detection.

    Каждая модель отвечает за свои классы; в Detection.model_name
    записывается, какая модель нашла объект. Ошибка одной модели
    не останавливает остальные.
    """

    def __init__(self, detectors: dict[str, object]) -> None:
        self.detectors = dict(detectors)
        self.last_timings_ms: dict[str, float] = {}
        self.last_counts: dict[str, int] = {}

    def predict(self, frame) -> list[Detection]:
        all_detections: list[Detection] = []

        for model_name, detector in self.detectors.items():
            started = time.perf_counter()

            try:
                detections = detector.predict(frame)
            except Exception:
                logger.exception("Модель '%s' завершилась ошибкой", model_name)
                detections = []

            self.last_timings_ms[model_name] = (time.perf_counter() - started) * 1000
            self.last_counts[model_name] = len(detections)

            for detection in detections:
                detection.model_name = model_name

            all_detections.extend(detections)

        return all_detections



# from src.inference.types import Detection
#
#
# class DetectionAggregator:
#     """
#     Объединяет результаты нескольких специализированных
#     моделей детекции.
#     """
#
#     def __init__(
#         self,
#         detectors: dict[str, object],
#     ) -> None:
#         self.detectors = detectors
#
#     def predict(self, frame) -> list[Detection]:
#         all_detections: list[Detection] = []
#
#         for model_name, detector in self.detectors.items():
#             detections = detector.predict(frame)
#
#             # Указываем, какая модель обнаружила объект
#             for detection in detections:
#                 detection.model_name = model_name
#
#             all_detections.extend(detections)
#
#         return all_detections

