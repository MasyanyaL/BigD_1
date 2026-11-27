import cv2

from src.inference.types import Detection

FONT = cv2.FONT_HERSHEY_SIMPLEX
DEFAULT_COLOR = (255, 255, 255)

COLORS = {
    # General
    "person": (255, 255, 0),
    "car": (255, 0, 255),
    "truck": (255, 0, 255),
    "bus": (255, 0, 255),
    "motorcycle": (255, 0, 255),
    "bicycle": (255, 0, 255),

    # PPE
    "no-helmet": (255, 165, 0),
    "helmet": (0, 255, 0),
    "no-vest": (255, 255, 0),
    "vest": (255, 0, 0),

    # Fire and smoke
    "fire": (0, 0, 255),
    "smoke": (128, 128, 128),

    # Spill
    "Spill": (0, 255, 255),
}

_COLORS_LOWER = {name.lower(): color for name, color in COLORS.items()}


def get_color(class_name: str):
    """Цвет класса без учёта регистра ("Fire" и "fire" — один цвет)."""
    return _COLORS_LOWER.get(class_name.strip().lower(), DEFAULT_COLOR)


def draw_box(img, x1, y1, x2, y2, color, label="", thickness=2, font_scale=0.5) -> None:
    """Рамка с подписью на закрашенной плашке (рисует на месте)."""
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

    if not label:
        return

    (tw, th), base = cv2.getTextSize(label, FONT, font_scale, 1)
    top = max(0, y1 - th - base - 4)
    cv2.rectangle(img, (x1, top), (x1 + tw + 6, top + th + base + 4), color, -1)
    cv2.putText(img, label, (x1 + 3, top + th + 2), FONT, font_scale,
                (0, 0, 0), 1, cv2.LINE_AA)


def draw_detections(
    frame,
    detections: list[Detection],
    show_model: bool = True,
    show_track: bool = True,
):
    """Возвращает копию кадра с нарисованными детекциями."""
    output = frame.copy()

    for det in detections:
        parts = []

        if show_track and det.track_id is not None:
            parts.append(f"#{det.track_id}")

        parts.append(f"{det.class_name} {det.confidence:.2f}")

        if show_model and det.model_name:
            parts.append(f"[{det.model_name}]")

        draw_box(
            output, det.x1, det.y1, det.x2, det.y2,
            get_color(det.class_name), " ".join(parts),
        )

    return output



#
# import cv2
#
# from src.inference.types import Detection
#
#
# COLORS = {
#     # General
#     "person": (255, 255, 0),
#     "car": (255, 0, 255),
#     "truck": (255, 0, 255),
#     "bus": (255, 0, 255),
#     "motorcycle": (255, 0, 255),
#     "bicycle": (255, 0, 255),
#
#     # PPE
#     "Gloves": (255, 165, 0),
#     "Hard_hat": (0, 255, 0),
#     "Mask": (255, 255, 0),
#     "Safety_boots": (255, 0, 255),
#     "Vest": (255, 0, 0),
#
#     # Fire and smoke
#     "fire": (0, 0, 255),
#     "smoke": (128, 128, 128),
#
#     # Spill
#     "Spill": (0, 255, 255),
# }
#
#
# def draw_detections(
#     frame,
#     detections: list[Detection],
# ):
#     output = frame.copy()
#
#     for det in detections:
#         color = COLORS.get(
#             det.class_name,
#             (255, 255, 255),
#         )
#
#         cv2.rectangle(
#             output,
#             (det.x1, det.y1),
#             (det.x2, det.y2),
#             color,
#             2,
#         )
#
#         label = (
#             f"{det.class_name}: {det.confidence:.2f}"
#             f" [{det.model_name}]"
#         )
#
#         cv2.putText(
#             output,
#             label,
#             (det.x1, max(20, det.y1 - 10)),
#             cv2.FONT_HERSHEY_SIMPLEX,
#             0.6,
#             color,
#             2,
#         )
#
#     return output
