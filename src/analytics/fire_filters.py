"""против типовых ложных срабатываний огня (hard negatives)."""
from __future__ import annotations

from typing import Callable

import cv2

from src.inference.types import Detection

DetectionFilter = Callable[[object, Detection], bool]


def fire_color_ratio(frame, bbox: tuple[int, int, int, int]) -> float:
    """
    Доля «огненных» пикселей внутри рамки: красно-оранжево-жёлтый тон,
    высокая насыщенность и яркость. Белые лампы и фары (низкая насыщенность)
    и синие/зелёные индикаторы под это условие не попадают.

    В OpenCV Hue лежит в диапазоне 0..179: красный — около 0 и 179,
    оранжевый — 10..20, жёлтый — 25..35.
    """
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(width, x2), min(height, y2)

    if x2 <= x1 or y2 <= y1:
        return 0.0

    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = ((hue <= 35) | (hue >= 170)) & (sat >= 90) & (val >= 140)
    return float(mask.mean())


def make_fire_color_filter(min_ratio: float) -> DetectionFilter:
    """Фильтр для DetectionEventEngine: пропускает рамку, если цвет похож на пламя."""

    def _filter(frame, det: Detection) -> bool:
        return fire_color_ratio(frame, (det.x1, det.y1, det.x2, det.y2)) >= min_ratio

    return _filter