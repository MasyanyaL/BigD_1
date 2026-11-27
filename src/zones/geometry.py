from __future__ import annotations

import cv2
import numpy as np

from src.inference.types import Detection


def bottom_center(det: Detection) -> tuple[int, int]:
    """Нижняя центральная точка рамки (ноги человека / колёса машины)."""
    return det.bottom_center


def normalize_to_pixels(polygon: list[list[float]], width: int, height: int) -> np.ndarray:
    """Переводит координаты [0..1] из YAML в пиксели."""
    return np.array(
        [[int(round(pt[0] * width)), int(round(pt[1] * height))] for pt in polygon],
        dtype=np.int32,
    )


def point_in_polygon(point: tuple[int, int], polygon_px) -> bool:
    """Проверяет, находится ли точка внутри полигона (граница считается внутри)."""
    contour = np.asarray(polygon_px, dtype=np.int32)
    px, py = float(point[0]), float(point[1])
    return cv2.pointPolygonTest(contour, (px, py), False) >= 0


def draw_polygon(
    frame,
    polygon_px: np.ndarray,
    color=(0, 0, 255),
    thickness: int = 2,
    fill_alpha: float = 0.0,
    label: str | None = None,
) -> None:
    """Рисует зону на кадре (на месте). fill_alpha > 0 — полупрозрачная заливка."""
    if fill_alpha > 0:
        overlay = frame.copy()
        cv2.fillPoly(overlay, [polygon_px], color)
        cv2.addWeighted(overlay, fill_alpha, frame, 1 - fill_alpha, 0, frame)

    cv2.polylines(frame, [polygon_px], isClosed=True, color=color, thickness=thickness)

    if label:
        x, y = int(polygon_px[:, 0].min()), int(polygon_px[:, 1].min())
        cv2.putText(frame, label, (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, color, 2, cv2.LINE_AA)




# import cv2
# import numpy as np
# from src.inference.types import Detection
#
# def bottom_center(det: Detection) -> tuple[int, int]:
#     """Возвращает нижнюю центральную точку рамки (ноги человека/колеса машины)."""
#     return ((det.x1 + det.x2) // 2, det.y2)
#
# def normalize_to_pixels(polygon: list[list[float]], width: int, height: int) -> np.ndarray:
#     """Переводит координаты [0..1] из YAML в пиксели."""
#     return np.array(
#         [[int(pt[0] * width), int(pt[1] * height)] for pt in polygon],
#         dtype=np.int32
#     )
#
# def point_in_polygon(point: tuple[int, int], polygon_px: np.ndarray) -> bool:
#     """Проверяет, находится ли точка внутри полигона."""
#     return cv2.pointPolygonTest(polygon_px, point, False) >= 0
#
# def draw_polygon(frame, polygon_px: np.ndarray, color=(0, 0, 255), thickness=2):
#     """Рисует зону на экране."""
#     cv2.polylines(frame, [polygon_px], isClosed=True, color=color, thickness=thickness)