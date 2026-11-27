from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2

from src.inference.detector import Detector
from src.inference.types import Detection


def normalize_class_name(name: str) -> str:
    """'Safety Vest' / 'Safety-Vest' / 'safety_vest' -> 'safety_vest'."""
    return name.strip().lower().replace("-", "_").replace(" ", "_")


DEFAULT_HELMET_CLASSES = ("hard_hat", "hardhat", "helmet")
DEFAULT_VEST_CLASSES = ("vest", "safety_vest")


@dataclass
class PPEAnalysis:
    """Результат проверки СИЗ для одного человека."""

    eligible: bool
    person_height: int
    detections: list[Detection]
    has_helmet: bool = False
    has_vest: bool = False
    # ok | too_small | bad_crop | blurry | inference_failed
    reason: str = "ok"
    blur_variance: float | None = None


class PPEAnalyzer:
    """
    Анализирует СИЗ отдельно для каждого обнаруженного человека.

    1. Проверяет размер человека и резкость crop.
    2. Вырезает его область из кадра.
    3. Запускает PPE Detector.
    4. Переводит координаты найденных объектов в систему исходного кадра
       и оставляет только те, что принадлежат этому человеку.
    """

    def __init__(
        self,
        detector: Detector,
        min_person_height: int = 120,
        crop_padding: float = 0.05,
        min_blur_variance: float = 20.0,
        helmet_classes: Iterable[str] | None = None,
        vest_classes: Iterable[str] | None = None,
        helmet_max_rel_y: float | None = None,
    ) -> None:
        if min_person_height < 1:
            raise ValueError("min_person_height должен быть положительным")

        if crop_padding < 0:
            raise ValueError("crop_padding не может быть отрицательным")

        self.detector = detector
        self.min_person_height = min_person_height
        self.crop_padding = crop_padding
        self.min_blur_variance = min_blur_variance
        self.helmet_classes = {
            normalize_class_name(c) for c in (helmet_classes or DEFAULT_HELMET_CLASSES)
        }
        self.vest_classes = {
            normalize_class_name(c) for c in (vest_classes or DEFAULT_VEST_CLASSES)
        }
        self.helmet_max_rel_y = helmet_max_rel_y

    @staticmethod
    def _skip(person_height: int, reason: str, blur: float | None = None) -> PPEAnalysis:
        return PPEAnalysis(
            eligible=False,
            person_height=person_height,
            detections=[],
            reason=reason,
            blur_variance=blur,
        )

    def analyze(self, frame, person: Detection) -> PPEAnalysis:
        frame_height, frame_width = frame.shape[:2]

        person_height = person.y2 - person.y1
        person_width = person.x2 - person.x1

        # Слишком маленького человека надёжно анализировать нельзя.
        if person_height < self.min_person_height:
            return self._skip(person_height, "too_small")

        if person_width <= 0 or person_height <= 0:
            return self._skip(person_height, "bad_crop")

        # Небольшое расширение crop, чтобы не обрезать края СИЗ.
        pad_x = int(person_width * self.crop_padding)
        pad_y = int(person_height * self.crop_padding)

        crop_x1 = max(0, person.x1 - pad_x)
        crop_y1 = max(0, person.y1 - pad_y)
        crop_x2 = min(frame_width, person.x2 + pad_x)
        crop_y2 = min(frame_height, person.y2 + pad_y)

        if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
            return self._skip(person_height, "bad_crop")

        crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]

        if crop.size == 0:
            return self._skip(person_height, "bad_crop")

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if blur_variance < self.min_blur_variance:
            return self._skip(person_height, "blurry", blur_variance)

        # PPE-модель получает только область конкретного человека.
        local_detections = self.detector.predict(crop)

        if not getattr(self.detector, "last_inference_ok", True):
            return self._skip(person_height, "inference_failed", blur_variance)

        global_detections: list[Detection] = []
        has_helmet = False
        has_vest = False

        for det in local_detections:
            # Координаты crop -> координаты исходного кадра.
            x1 = det.x1 + crop_x1
            y1 = det.y1 + crop_y1
            x2 = det.x2 + crop_x1
            y2 = det.y2 + crop_y1

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            # Центр СИЗ должен лежать внутри рамки ЭТОГО человека
            # (в crop могут попасть соседи).
            belongs_to_person = (
                person.x1 <= center_x <= person.x2
                and person.y1 <= center_y <= person.y2
            )

            if not belongs_to_person:
                continue

            class_name = normalize_class_name(det.class_name)
            is_helmet = class_name in self.helmet_classes
            is_vest = class_name in self.vest_classes

            # Каска должна быть в верхней части фигуры.
            if is_helmet and self.helmet_max_rel_y is not None:
                rel_y = (center_y - person.y1) / person_height
                if rel_y > self.helmet_max_rel_y:
                    continue

            if is_helmet:
                has_helmet = True
            elif is_vest:
                has_vest = True

            global_detections.append(
                Detection(
                    class_id=det.class_id,
                    class_name=det.class_name,
                    confidence=det.confidence,
                    x1=x1, y1=y1, x2=x2, y2=y2,
                    model_name="ppe",
                    # Найденное СИЗ относится к этому человеку.
                    track_id=person.track_id,
                )
            )

        return PPEAnalysis(
            eligible=True,
            person_height=person_height,
            detections=global_detections,
            has_helmet=has_helmet,
            has_vest=has_vest,
            reason="ok",
            blur_variance=blur_variance,
        )




# from __future__ import annotations
# import cv2
#
# from dataclasses import dataclass
#
# from src.inference.detector import Detector
# from src.inference.types import Detection
#
#
# @dataclass
# class PPEAnalysis:
#     """Результат проверки СИЗ для одного человека."""
#
#     eligible: bool
#     person_height: int
#     detections: list[Detection]
#     has_helmet: bool = False
#     has_vest: bool = False
#
#
# class PPEAnalyzer:
#     """
#     Анализирует СИЗ отдельно для каждого обнаруженного человека.
#
#     1. Проверяет размер человека.
#     2. Вырезает его область из кадра.
#     3. Запускает PPE Detector.
#     4. Переводит координаты найденных объектов обратно
#        в систему координат исходного кадра.
#     """
#
#     def __init__(
#         self,
#         detector: Detector,
#         min_person_height: int = 120,
#         crop_padding: float = 0.05,
#         min_blur_variance: float = 20.0
#     ) -> None:
#         if min_person_height < 1:
#             raise ValueError("min_person_height должен быть положительным")
#
#         if crop_padding < 0:
#             raise ValueError("crop_padding не может быть отрицательным")
#
#         self.detector = detector
#         self.min_person_height = min_person_height
#         self.crop_padding = crop_padding
#         self.min_blur_variance = min_blur_variance
#
#     def analyze(
#         self,
#         frame,
#         person: Detection,
#     ) -> PPEAnalysis:
#         frame_height, frame_width = frame.shape[:2]
#
#         person_height = person.y2 - person.y1
#
#         # Слишком маленького человека надёжно анализировать нельзя.
#         if person_height < self.min_person_height:
#             return PPEAnalysis(
#                 eligible=False,
#                 person_height=person_height,
#                 detections=[],
#             )
#
#         # Размеры рамки человека.
#         person_width = person.x2 - person.x1
#
#         if person_width <= 0 or person_height <= 0:
#             return PPEAnalysis(
#                 eligible=False,
#                 person_height=person_height,
#                 detections=[],
#             )
#
#         # Небольшое расширение crop, чтобы не обрезать края СИЗ.
#         pad_x = int(person_width * self.crop_padding)
#         pad_y = int(person_height * self.crop_padding)
#
#         crop_x1 = max(0, person.x1 - pad_x)
#         crop_y1 = max(0, person.y1 - pad_y)
#         crop_x2 = min(frame_width, person.x2 + pad_x)
#         crop_y2 = min(frame_height, person.y2 + pad_y)
#
#         if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
#             return PPEAnalysis(
#                 eligible=False,
#                 person_height=person_height,
#                 detections=[],
#             )
#
#         crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
#
#         if crop.size == 0:
#             return PPEAnalysis(
#                 eligible=False,
#                 person_height=person_height,
#                 detections=[],
#             )
#         gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
#         blur_variance = cv2.Laplacian(
#             gray,
#             cv2.CV_64F,
#         ).var()
#
#         if blur_variance < self.min_blur_variance:
#             return PPEAnalysis(
#                 eligible=False,
#                 person_height=person_height,
#                 detections=[],
#             )
#
#         # PPE-модель получает только область конкретного человека.
#         local_detections = self.detector.predict(crop)
#         if not self.detector.last_inference_ok:
#             return PPEAnalysis(
#                 eligible=False,
#                 person_height=person_height,
#                 detections=[],
#             )
#
#         global_detections: list[Detection] = []
#
#         has_helmet = False
#         has_vest = False
#
#         for det in local_detections:
#             # Переводим локальные координаты crop
#             # в координаты исходного кадра.
#             x1 = det.x1 + crop_x1
#             y1 = det.y1 + crop_y1
#             x2 = det.x2 + crop_x1
#             y2 = det.y2 + crop_y1
#
#             center_x = (x1 + x2) // 2
#             center_y = (y1 + y2) // 2
#
#             # Центр СИЗ должен находиться внутри рамки человека.
#             # Это дополнительная проверка корректности сопоставления.
#             belongs_to_person = (
#                 person.x1 <= center_x <= person.x2
#                 and person.y1 <= center_y <= person.y2
#             )
#
#             if not belongs_to_person:
#                 continue
#
#             # Сопоставляем названия классов без учёта регистра.
#             class_name = det.class_name.strip().lower()
#
#             if class_name in {"hard_hat", "helmet"}:
#                 has_helmet = True
#
#             elif class_name == "vest":
#                 has_vest = True
#
#             global_detections.append(
#                 Detection(
#                     class_id=det.class_id,
#                     class_name=det.class_name,
#                     confidence=det.confidence,
#                     x1=x1,
#                     y1=y1,
#                     x2=x2,
#                     y2=y2,
#                     model_name="ppe",
#                     # Найденное СИЗ относится к этому человеку.
#                     track_id=person.track_id,
#                 )
#             )
#
#         return PPEAnalysis(
#             eligible=True,
#             person_height=person_height,
#             detections=global_detections,
#             has_helmet=has_helmet,
#             has_vest=has_vest,
#         )
