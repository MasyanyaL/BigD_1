"""Боковая информационная панель демонстрации.

ВАЖНО: cv2.putText не умеет кириллицу — весь текст на экране латиницей.
"""
from __future__ import annotations

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX

BG = (32, 32, 32)
FG = (235, 235, 235)
DIM = (150, 150, 150)
ACCENT = (0, 200, 255)
OK = (0, 200, 0)
WARN = (0, 215, 255)
BAD = (60, 60, 255)

# Строка панели: (подпись, значение) или (подпись, значение, цвет).
# Пустое значение = заголовок раздела.
Row = tuple


def _fit(text: str, scale: float, max_width: int) -> str:
    """Обрезает текст по ширине."""
    while text and cv2.getTextSize(text, FONT, scale, 1)[0][0] > max_width:
        text = text[:-1]
    return text


def render_panel(
    height: int,
    width: int,
    title: str,
    rows: list[Row],
    events: list[str],
    footer: list[str],
    banner: str | None = None,
) -> np.ndarray:
    panel = np.full((height, width, 3), BG, np.uint8)
    margin = 10
    line_h = 20
    max_w = width - 2 * margin

    def put(text, y, color=FG, scale=0.5, x=margin, thickness=1):
        cv2.putText(panel, _fit(text, scale, width - x - margin), (x, y),
                    FONT, scale, color, thickness, cv2.LINE_AA)

    footer_top = height - 12 - line_h * len(footer)

    y = 26
    put(title, y, ACCENT, 0.65, thickness=2)
    y += 10

    if banner:
        y += line_h
        put(banner, y, BAD, 0.5, thickness=2)

    def has_space(limit: int = footer_top) -> bool:
        return y + line_h < limit

    # Под журнал событий всегда оставляем место (заголовок + 3 строки)
    rows_limit = footer_top - 4 * line_h - 6

    for row in rows:
        if not has_space(rows_limit):
            break

        label, value = row[0], row[1]
        color = row[2] if len(row) > 2 else FG

        if value == "":
            y += line_h + 6
            put(label, y, ACCENT, 0.5, thickness=1)
            cv2.line(panel, (margin, y + 4), (margin + max_w, y + 4), (70, 70, 70), 1)
            continue

        y += line_h
        label_text = f"{label}:"
        label_w = cv2.getTextSize(label_text, FONT, 0.5, 1)[0][0]
        put(label_text, y, DIM)
        put(value, y, color, x=margin + label_w + 8)

    # Журнал событий
    if has_space():
        y += line_h + 6
        put("Events", y, ACCENT, 0.5)
        cv2.line(panel, (margin, y + 4), (margin + max_w, y + 4), (70, 70, 70), 1)

        if not events:
            y += line_h
            put("-", y, DIM)

        for line in events:
            if not has_space():
                break
            y += line_h
            put(line, y, BAD, 0.45)

    # Подсказки по клавишам
    fy = footer_top + line_h
    cv2.line(panel, (margin, footer_top), (margin + max_w, footer_top), (70, 70, 70), 1)
    for line in footer:
        put(line, fy, DIM, 0.45)
        fy += line_h

    return panel


def compose(image: np.ndarray, panel: np.ndarray) -> np.ndarray:
    """Кадр слева, панель справа."""
    return np.hstack([image, panel])


def draw_mini_overlay(image: np.ndarray, lines: list[str]) -> np.ndarray:
    """Маленькая вставка в углу кадра (режим без панели)."""
    out = image.copy()
    h = 8 + 20 * len(lines)
    w = max(cv2.getTextSize(t, FONT, 0.5, 1)[0][0] for t in lines) + 16
    cv2.rectangle(out, (0, 0), (w, h), BG, -1)
    for i, text in enumerate(lines):
        cv2.putText(out, text, (8, 20 + 20 * i), FONT, 0.5, FG, 1, cv2.LINE_AA)
    return out
