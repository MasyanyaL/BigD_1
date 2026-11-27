from __future__ import annotations

import logging
from typing import Iterable

from src.inference.types import Detection

logger = logging.getLogger(__name__)


class Detector:
    """
    Обёртка над одной YOLO-моделью. Возвращает нейтральные Detection.

    Для ByteTrack используйте src.tracking.TrackedDetector
    (или use_tracking=True — оставлено для совместимости).

    Фильтр allowed_classes не зависит от регистра: "Fire" == "fire".
    """

    def __init__(
        self,
        model_path: str,
        confidence: float = 0.4,
        model_name: str = "unknown",
        allowed_classes: Iterable[str] | None = None,
        use_tracking: bool = False,
        tracker: str = "bytetrack.yaml",
        track_confidence: float | None = None,
    ) -> None:
        self.confidence = confidence
        self.track_confidence = track_confidence
        self.model_name = model_name
        self.allowed_classes = (
            None if allowed_classes is None else set(allowed_classes)
        )
        self._allowed_lower = (
            None
            if allowed_classes is None
            else {str(name).strip().lower() for name in allowed_classes}
        )
        self.use_tracking = use_tracking
        self.tracker = tracker

        # Результат последнего predict(): False, если инференс упал.
        self.last_inference_ok = True

        try:
            from ultralytics import YOLO

            self.model = YOLO(model_path)
        except Exception as exc:
            logger.exception(
                "Не удалось загрузить модель '%s' из '%s'", model_name, model_path
            )
            raise RuntimeError(
                f"Ошибка загрузки модели '{model_name}' ({model_path}): {exc}"
            ) from exc

        logger.info(
            "Модель загружена: %s (%s), tracking=%s",
            model_name, model_path, use_tracking,
        )
        self._warn_unknown_classes()

    # ------------------------------------------------------------------

    def _warn_unknown_classes(self) -> None:
        """Предупреждает об опечатках в allowed_classes (класса нет в модели)."""
        if not self._allowed_lower:
            return

        try:
            model_classes = {str(n).strip().lower() for n in self.model.names.values()}
        except Exception:
            return

        unknown = self._allowed_lower - model_classes
        if unknown:
            logger.warning(
                "Модель '%s': классов %s нет в модели. Доступные: %s",
                self.model_name, sorted(unknown), sorted(model_classes),
            )

    def _run_model(self, frame, conf: float):
        if self.use_tracking:
            return self.model.track(
                frame,
                conf=conf,
                verbose=False,
                persist=True,
                tracker=self.tracker,
            )[0]

        return self.model.predict(frame, conf=conf, verbose=False)[0]

    def reset_tracking(self) -> None:
        """Сбрасывает состояние трекера (Track ID начнутся заново)."""
        predictor = getattr(self.model, "predictor", None)

        for tracker in getattr(predictor, "trackers", None) or []:
            try:
                tracker.reset()
            except Exception:
                logger.warning("Не удалось сбросить трекер модели '%s'", self.model_name)

    def predict(self, frame) -> list[Detection]:
        """Возвращает список унифицированных детекций."""
        self.last_inference_ok = False

        conf = self.confidence
        if self.use_tracking and self.track_confidence is not None:
            conf = self.track_confidence

        try:
            result = self._run_model(frame, conf)
            self.last_inference_ok = True
        except Exception:
            logger.exception("Ошибка инференса модели '%s'", self.model_name)
            return []

        if result is None or result.boxes is None or len(result.boxes) == 0:
            return []

        detections: list[Detection] = []
        names = result.names

        for box in result.boxes:
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            class_name = str(names[class_id])

            if (
                self._allowed_lower is not None
                and class_name.strip().lower() not in self._allowed_lower
            ):
                continue

            track_id: int | None = None
            if self.use_tracking and box.id is not None:
                track_id = int(box.id.item())

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=confidence,
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    model_name=self.model_name,
                    track_id=track_id,
                )
            )

        return detections




# from __future__ import annotations
#
# import logging
#
# from ultralytics import YOLO
#
# from src.inference.types import Detection
#
# logger = logging.getLogger(__name__)
#
#
# class Detector:
#     """
#     Обёртка над одной YOLO-моделью.
#
#     - use_tracking=False → predict (этап 3, baseline)
#     - use_tracking=True  → track    (этап 5, нужен Track ID)
#     """
#
#     def __init__(
#         self,
#         model_path: str,
#         confidence: float = 0.4,
#         model_name: str = "unknown",
#         allowed_classes: set[str] | None = None,
#         use_tracking: bool = False,
#         tracker: str = "bytetrack.yaml",
#         last_inference_ok = True,
#     ) -> None:
#         self.confidence = confidence
#         self.model_name = model_name
#         self.allowed_classes = allowed_classes
#         self.use_tracking = use_tracking
#         self.tracker = tracker
#
#         try:
#             self.model = YOLO(model_path)
#         except Exception as exc:
#             logger.exception(
#                 "Не удалось загрузить модель '%s' из '%s'", model_name, model_path
#             )
#             raise RuntimeError(
#                 f"Ошибка загрузки модели '{model_name}' ({model_path}): {exc}"
#             ) from exc
#
#         logger.info(
#             "Модель загружена: %s (%s), tracking=%s",
#             model_name, model_path, use_tracking,
#         )
#
#     def predict(self, frame) -> list[Detection]:
#         """Возвращает список унифицированных детекций."""
#
#         self.last_inference_ok = False
#
#         try:
#             if self.use_tracking:
#                 result = self.model.track(
#                     frame,
#                     conf=self.confidence,
#                     verbose=False,
#                     persist=True,
#                     tracker=self.tracker,
#                 )[0]
#             else:
#                 result = self.model.predict(
#                     frame,
#                     conf=self.confidence,
#                     verbose=False,
#                 )[0]
#
#             self.last_inference_ok = True
#
#         except Exception:
#             logger.exception(
#                 "Ошибка инференса модели '%s'",
#                 self.model_name,
#             )
#             return []
#
#         if result is None or result.boxes is None or len(result.boxes) == 0:
#             return []
#
#         detections: list[Detection] = []
#         names = result.names
#
#         for box in result.boxes:
#             class_id = int(box.cls.item())
#             confidence = float(box.conf.item())
#             class_name = str(names[class_id])
#
#             if (
#                     self.allowed_classes is not None
#                     and class_name not in self.allowed_classes
#             ):
#                 continue
#
#             track_id: int | None = None
#
#             if self.use_tracking and box.id is not None:
#                 track_id = int(box.id.item())
#
#             x1, y1, x2, y2 = map(
#                 int,
#                 box.xyxy[0].tolist(),
#             )
#
#             detections.append(
#                 Detection(
#                     class_id=class_id,
#                     class_name=class_name,
#                     confidence=confidence,
#                     x1=x1,
#                     y1=y1,
#                     x2=x2,
#                     y2=y2,
#                     model_name=self.model_name,
#                     track_id=track_id,
#                 )
#             )
#
#         return detections