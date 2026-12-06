from __future__ import annotations

from typing import Iterable

from src.inference.detector import Detector


class TrackedDetector(Detector):
    """
    Детектор + ByteTrack (встроенный трекер Ultralytics).

    Наружу отдаёт тот же нейтральный формат Detection (track_id + class + confidence + bbox),
    поэтому EventEngine ничего не знает ни про YOLO, ни про ByteTrack.
    track_confidence ниже обычного confidence: ByteTrack использует и слабые рамки
    для сохранения ID; итоговый порог события задаёт EventEngine.
    """

    def __init__(
        self,
        model_path: str,
        confidence: float = 0.4,
        model_name: str = "unknown",
        allowed_classes: Iterable[str] | None = None,
        tracker: str = "bytetrack.yaml",
        track_confidence: float | None = None,
        device: str | int | None = None,
        half: bool = False,
        imgsz: int | None = None,
    ) -> None:
        super().__init__(
            model_path=model_path,
            confidence=confidence,
            model_name=model_name,
            allowed_classes=allowed_classes,
            use_tracking=True,
            tracker=tracker,
            track_confidence=track_confidence,
            device=device,
            half=half,
            imgsz=imgsz,
        )