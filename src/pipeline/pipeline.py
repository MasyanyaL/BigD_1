from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field

from src.events.detection_engine import DetectionEventEngine
from src.events.engine import EventEngine
from src.events.ppe_engine import PPEEventEngine
from src.inference.types import Detection
from src.pipeline.preprocess import resize_to_width
from src.zones.geometry import normalize_to_pixels

logger = logging.getLogger(__name__)


@dataclass
class FrameResult:
    frame: object                                  # кадр после preprocessing
    detections: list[Detection]                    # general (с Track ID) + fire_smoke + spill
    ppe_detections: list[Detection]                # СИЗ в координатах кадра
    timings_ms: dict[str, float]
    polygons: dict[str, object] = field(default_factory=dict)  # zone_id -> полигон в пикселях
    new_events: int = 0


class VisionPipeline:
    """
    Один кадр -> все модели -> все аналитические движки -> события.

        preprocess -> inference (general+tracking, fire_smoke, spill)
                   -> postprocess (люди, полигоны зон)
                   -> events (зоны, дым/огонь/разлив, person_detected)
                   -> ppe (person -> crop -> PPE-модель, нарушения СИЗ)

    Все движки пишут события через ОДНО хранилище и ОДИН формат make_event().
    Время каждой стадии пишется в FrameResult.timings_ms (для benchmark и API).
    Зависимости передаются снаружи — поэтому pipeline тестируется на подменных детекторах.
    """

    def __init__(
        self,
        config: dict,
        detectors: dict[str, object],
        zones_norm: dict[str, list[list[float]]],
        zone_engines: dict[str, EventEngine],
        ppe_engine: PPEEventEngine | None = None,
        detection_engine: DetectionEventEngine | None = None,
        general_name: str = "general", storage=None,
    ) -> None:
        self.config = config
        self.detectors = detectors
        self.general_name = general_name
        self.zones_norm = dict(zones_norm)
        self.zone_engines = dict(zone_engines)
        self.ppe_engine = ppe_engine
        self.detection_engine = detection_engine
        self.storage = storage
        self.max_width = int(config.get("video", {}).get("max_width", 1000))

        # RLock: API может менять пороги/зоны, пока идёт обработка кадра
        self.lock = threading.RLock()

    # ---------- служебное ----------

    def event_sources(self) -> list:
        """Все движки, у которых есть recent_events / events_total."""
        sources: list = list(self.zone_engines.values())
        if self.ppe_engine is not None:
            sources.append(self.ppe_engine)
        if self.detection_engine is not None:
            sources.append(self.detection_engine)
        return sources

    @property
    def events_total(self) -> int:
        return sum(source.events_total for source in self.event_sources())

    def reset(self) -> None:
        """Сброс трекера и состояния движков (например, при перезапуске видео)."""
        with self.lock:
            general = self.detectors.get(self.general_name)
            if general is not None and hasattr(general, "reset_tracking"):
                general.reset_tracking()
            for source in self.event_sources():
                source.reset()

    def _overlap_ratio(self,a, b) -> float:
        ix = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
        iy = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
        return ix * iy / max(1, (a.x2 - a.x1) * (a.y2 - a.y1))

    # ---------- обработка кадра ----------

    def process(self, frame, ts: float) -> FrameResult:
        """ts — время кадра в секундах (frame_idx / fps для файла, monotonic для потока)."""
        with self.lock:
            return self._process(frame, ts)

    def _process(self, frame, ts: float) -> FrameResult:
        timings: dict[str, float] = {}
        started = time.perf_counter()
        events_before = self.events_total

        # 1. preprocessing
        t0 = time.perf_counter()
        frame = resize_to_width(frame, self.max_width)
        timings["preprocess_ms"] = (time.perf_counter() - t0) * 1000

        # 2. inference: ошибка одной модели не останавливает остальные
        detections: list[Detection] = []
        inference_total = 0.0
        for name, detector in self.detectors.items():
            t0 = time.perf_counter()
            try:
                found = detector.predict(frame)
            except Exception:
                logger.exception("Модель '%s' завершилась ошибкой", name)
                found = []
            elapsed = (time.perf_counter() - t0) * 1000
            timings[f"inference_{name}_ms"] = elapsed
            inference_total += elapsed
            detections.extend(found)
        timings["inference_ms"] = inference_total

        # 3. postprocessing: люди и полигоны зон в пикселях
        t0 = time.perf_counter()
        height, width = frame.shape[:2]
        general = [d for d in detections if d.model_name == self.general_name]
        persons = [d for d in general if d.class_name == "person"]
        max_overlap = float((self.config.get("spill") or {}).get("max_person_overlap", 0.5))
        if persons:
            detections = [
                d for d in detections
                if not (d.model_name == "spill"
                        and any(self._overlap_ratio(d, p) > max_overlap for p in persons))
            ]
        polygons = {
            zone_id: normalize_to_pixels(points, width, height)
            for zone_id, points in self.zones_norm.items()
        }
        timings["postprocess_ms"] = (time.perf_counter() - t0) * 1000

        # 4. события: зоны, дым/огонь/разлив, person_detected
        t0 = time.perf_counter()
        for zone_id, polygon in polygons.items():
            engine = self.zone_engines.get(zone_id)
            if engine is not None:
                engine.process(general, polygon, frame, now=ts)
        if self.detection_engine is not None:
            self.detection_engine.process(frame, detections, now=ts)
        timings["event_ms"] = (time.perf_counter() - t0) * 1000

        # 5. СИЗ (внутри — второй inference по crop каждого человека)
        ppe_detections: list[Detection] = []
        t0 = time.perf_counter()
        if self.ppe_engine is not None:
            try:
                ppe_detections = self.ppe_engine.process(frame, persons, now=ts)
            except Exception:
                logger.exception("Ошибка проверки СИЗ")
        timings["ppe_ms"] = (time.perf_counter() - t0) * 1000

        timings["total_ms"] = (time.perf_counter() - started) * 1000

        return FrameResult(
            frame=frame,
            detections=detections,
            ppe_detections=ppe_detections,
            timings_ms=timings,
            polygons=polygons,
            new_events=self.events_total - events_before,
        )

        # ---------- изменение конфигурации «на лету» (REST API, этап 9) ----------

    # ключ API -> имена правил DetectionEventEngine
    THRESHOLD_RULES = {
        "fire_confidence": ("fire",),
        "smoke_confidence": ("smoke",),
        "spill_confidence": ("spill",),
        "person_confidence": ("person_detected",),
    }

    def _detector_floor(self, model_name: str) -> float | None:
        """Нижний порог, ниже которого детектор детекции вообще не отдаёт."""
        detector = self.detectors.get(model_name)
        if detector is None:
            return None
        if getattr(detector, "use_tracking", False) and getattr(detector, "track_confidence", None) is not None:
            return float(detector.track_confidence)
        value = getattr(detector, "confidence", None)
        return None if value is None else float(value)

    def get_thresholds(self) -> dict[str, float]:
        with self.lock:
            result: dict[str, float] = {}
            engine = self.detection_engine

            for key, rule_names in self.THRESHOLD_RULES.items():
                for rule_name in rule_names:
                    if engine is not None and rule_name in engine.rules:
                        result[key] = engine.rules[rule_name].min_confidence

            if "person_confidence" not in result and self.zone_engines:
                result["person_confidence"] = next(iter(self.zone_engines.values())).person_confidence

            return result

    def apply_thresholds(self, values: dict[str, float]) -> dict:
        """Меняет пороги confidence. Возвращает {'applied': {...}, 'ignored': [...], 'warnings': [...]}."""
        applied: dict[str, float] = {}
        ignored: list[str] = []
        warnings: list[str] = []

        with self.lock:
            for key, raw in values.items():
                if key not in self.THRESHOLD_RULES:
                    ignored.append(key)
                    continue

                value = float(raw)
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"{key}: порог должен быть в диапазоне 0..1")

                done = False

                if key == "person_confidence":
                    for engine in self.zone_engines.values():
                        engine.person_confidence = value
                        done = True

                if self.detection_engine is not None:
                    for rule_name in self.THRESHOLD_RULES[key]:
                        if self.detection_engine.set_min_confidence(rule_name, value):
                            done = True
                            model = self.detection_engine.rules[rule_name].model_name
                            floor = self._detector_floor(model)
                            if floor is not None and value < floor:
                                warnings.append(
                                    f"{key}={value}: ниже порога детектора {floor} "
                                    f"(модель '{model}'), реально будет действовать {floor}"
                                )

                if done:
                    applied[key] = value
                else:
                    ignored.append(key)

        if applied:
            logger.warning("Пороги изменены через API: %s", applied)

        return {"applied": applied, "ignored": ignored, "warnings": warnings}

    @staticmethod
    def validate_zone(zone_id: str, points) -> list[list[float]]:
        if not zone_id or not isinstance(zone_id, str):
            raise ValueError("Пустой идентификатор зоны")
        if not isinstance(points, list) or len(points) < 3:
            raise ValueError(f"Зона '{zone_id}': нужно минимум 3 точки")

        clean: list[list[float]] = []
        for point in points:
            if len(point) != 2:
                raise ValueError(f"Зона '{zone_id}': точка должна быть [x, y]")
            x, y = float(point[0]), float(point[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError(f"Зона '{zone_id}': координаты должны быть в диапазоне 0..1")
            clean.append([x, y])
        return clean

    def get_zones(self) -> dict[str, list[list[float]]]:
        with self.lock:
            return {zone_id: [list(p) for p in pts] for zone_id, pts in self.zones_norm.items()}

    def set_zones(self, zones: dict[str, list]) -> dict[str, list[list[float]]]:
        """Добавляет/заменяет перечисленные зоны (остальные не трогает)."""
        checked = {zone_id: self.validate_zone(zone_id, pts) for zone_id, pts in zones.items()}

        with self.lock:
            for zone_id, points in checked.items():
                self.zones_norm[zone_id] = points
                if zone_id in self.zone_engines:
                    self.zone_engines[zone_id].reset()  # новая геометрия — старые окна недействительны
                else:
                    self.zone_engines[zone_id] = EventEngine(
                        self.config, zone_id=zone_id, storage=self.storage
                    )
            logger.warning("Зоны изменены через API: %s", sorted(checked))
            return self.get_zones()

