from __future__ import annotations

import logging

from src.analytics.ppe import PPEAnalyzer
from src.events.engine import EventEngine
from src.events.ppe_engine import PPEEventEngine
from src.events.storage import EventStorage, NullStorage
from src.inference.agregator import DetectionAggregator
from src.inference.detector import Detector
from src.tracking import TrackedDetector

logger = logging.getLogger(__name__)


class PipelineBuilder:
    """
    Единственное место, где объекты создаются из configuration.yaml.
    Все демо (и потом main.py) берут модели, пороги и зоны отсюда,
    ничего не дублируя. Модели загружаются лениво и кэшируются.
    """

    def __init__(self, config: dict, save_events: bool = True) -> None:
        self.config = config
        self.save_events = save_events

        self._detectors: dict[tuple[str, bool], Detector] = {}
        self._aggregator: DetectionAggregator | None = None
        self._engines: dict[str, EventEngine] | None = None
        self._ppe_engine: PPEEventEngine | None = None
        self._storage = None

    # ---------- хранилище ----------

    @property
    def storage(self):
        if self._storage is None:
            if self.save_events:
                storage_cfg = self.config.get("storage", {})
                self._storage = EventStorage(
                    root=storage_cfg.get("root", "events"),
                    retention_days=int(storage_cfg.get("retention_days", 30)),
                )
            else:
                self._storage = NullStorage()
        return self._storage

    # ---------- модели ----------

    def model_names(self, enabled_only: bool = True) -> list[str]:
        """Имена моделей из секции models (скаляры вроде person_confidence пропускаются)."""
        return [
            name
            for name, cfg in self.config.get("models", {}).items()
            if isinstance(cfg, dict) and (cfg.get("enabled", True) or not enabled_only)
        ]

    def detector(self, name: str, tracking: bool = False) -> Detector:
        key = (name, tracking)

        if key not in self._detectors:
            cfg = self.config.get("models", {}).get(name)
            if not isinstance(cfg, dict):
                raise KeyError(f"Модель '{name}' не описана в configuration.yaml (секция models)")

            common = dict(
                model_path=cfg["path"],
                confidence=float(cfg["confidence"]),
                model_name=name,
                allowed_classes=cfg.get("allowed_classes"),
            )

            if tracking:
                self._detectors[key] = TrackedDetector(
                    tracker=self.config.get("tracking", {}).get("tracker", "bytetrack.yaml"),
                    track_confidence=cfg.get("track_confidence"),
                    **common,
                )
            else:
                self._detectors[key] = Detector(**common)

        return self._detectors[key]

    def aggregator(self) -> DetectionAggregator:
        """Агрегатор всех включённых моделей (этап 4)."""
        if self._aggregator is None:
            self._aggregator = DetectionAggregator(
                {name: self.detector(name) for name in self.model_names()}
            )
        return self._aggregator

    # ---------- зоны и события ----------

    def zones_norm(self) -> dict[str, list[list[float]]]:
        """Полигоны в нормированных координатах [0..1]; некорректные пропускаются."""
        zones: dict[str, list[list[float]]] = {}

        for zone_id, points in (self.config.get("zones") or {}).items():
            valid = (
                isinstance(points, list)
                and len(points) >= 3
                and all(
                    len(p) == 2 and 0.0 <= float(p[0]) <= 1.0 and 0.0 <= float(p[1]) <= 1.0
                    for p in points
                )
            )
            if valid:
                zones[zone_id] = points
            else:
                logger.warning("Зона '%s' пропущена: нужно >= 3 точек в диапазоне [0..1]", zone_id)

        return zones

    def event_engines(self) -> dict[str, EventEngine]:
        """По одному EventEngine на каждую зону."""
        if self._engines is None:
            self._engines = {
                zone_id: EventEngine(self.config, zone_id=zone_id, storage=self.storage)
                for zone_id in self.zones_norm()
            }
        return self._engines

    # ---------- контроль СИЗ ----------

    def ppe_engine(self) -> PPEEventEngine:
        if self._ppe_engine is None:
            ppe_cfg = self.config.get("ppe", {})

            analyzer = PPEAnalyzer(
                detector=self.detector("ppe"),
                min_person_height=int(ppe_cfg.get("min_person_height_px", 120)),
                crop_padding=float(ppe_cfg.get("crop_padding", 0.05)),
                min_blur_variance=float(ppe_cfg.get("min_blur_variance", 20.0)),
                helmet_classes=ppe_cfg.get("helmet_classes"),
                vest_classes=ppe_cfg.get("vest_classes"),
                helmet_max_rel_y=ppe_cfg.get("helmet_max_rel_y"),
            )
            self._ppe_engine = PPEEventEngine(self.config, analyzer, storage=self.storage)

        return self._ppe_engine


