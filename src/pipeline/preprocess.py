from __future__ import annotations

import cv2


def resize_to_width(frame, max_width: int):
    """Уменьшает кадр до max_width по ширине (0 = не менять), сохраняя пропорции."""
    height, width = frame.shape[:2]

    if max_width and width > max_width:
        return cv2.resize(frame, (max_width, int(height * max_width / width)))

    return frame
