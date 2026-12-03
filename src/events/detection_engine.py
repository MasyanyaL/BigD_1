from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Callable

from src.analytics.fire_filters import make_fire_color_filter
from src.events.storage import EventStorage, make_event
from src.events.temporal import TemporalConfirm
from src.inference.types import Detection
from src.inference.vizualization import draw_box, get_color

logger = logging.getLogger(__name__)

DetectionFilter = Callable[[object, Detection], bool]


def _norm(name: str) -> str:
    return str(name).strip().lower()


@dataclass
class DetectionRule:
    """Правило: «класс X модели M, найденный в n из m кадров, = событие E»."""

    name: str                      # fire / smoke / spill / person_detected
    event_type: str                # fire_detected / smoke_detected / ...
    classes: frozenset[str]
    min_confidence: float
    model_name: str = ""           # "" = детекции любой модели
    confirmation_n: int = 3
    confirmation_m: int = 5
    cooldown_sec: float = 10.0
    per_track: bool = False        # True: отдельное окно для каждого Track ID
    min_area_ratio: float = 0.0    # доля площади кадра; отсекает мелкие блики/шум

    def __post_init__(self) -> None:
        self.classes = frozenset(_norm(c) for c in self.classes)
        # Проверка n/m при создании правила, а не при первом событии
        TemporalConfirm(n=self.confirmation_n, m=self.confirmation_m)


@dataclass
class _KeyState:
    confirmer: TemporalConfirm
    active: bool = False
    first_seen: float | None = None
    best: Detection | None = None


class DetectionEventEngine:
    """
    Универсальный движок событий по классу детекции (дым, огонь, разлив,
    person_detected). Ничего не знает про YOLO: получает список Detection.

    Для каждого правила (и Track ID, если per_track):
      1. отбор детекций: модель, класс, confidence, минимальная площадь, фильтр;
      2. скользящее окно n из m (TemporalConfirm);
      3. cooldown между событиями;
      4. событие «закрывается», когда в окне меньше n детекций;
      5. в details пишется latency_sec — время от первого признака до события.
    """

    def __init__(
        self,
        config: dict,
        rules: list[DetectionRule],
        storage=None,
        filters: dict[str, DetectionFilter] | None = None,
    ) -> None:
        self.rules: dict[str, DetectionRule] = {rule.name: rule for rule in rules}
        self.filters = dict(filters or {})
        self.camera_id = config.get("camera", {}).get("id", "cam_unknown")
        self.track_ttl = float(config.get("events", {}).get("track_ttl_sec", 60))

        if storage is None:
            storage_cfg = config.get("storage", {})
            storage = EventStorage(
                root=storage_cfg.get("root", "events"),
                retention_days=int(storage_cfg.get("retention_days", 30)),
            )
        self.storage = storage

        # Для панели демонстрации
        self.recent_events: deque[dict] = deque(maxlen=8)
        self.events_total = 0
        self.status: dict[str, dict] = {}
        self.last_latency: dict[str, float] = {}

        self.reset()

    # ---------- состояние ----------

    def reset(self) -> None:
        self._state: dict[tuple[str, int], _KeyState] = {}
        self._last_event: dict[tuple[str, int], float] = {}
        self._last_seen: dict[tuple[str, int], float] = {}
        self._last_cleanup: float | None = None
        self.status = {}

    def set_min_confidence(self, rule_name: str, value: float) -> bool:
        """Меняет порог правила «на лету» (POST /config/thresholds). False — правила нет."""
        rule = self.rules.get(rule_name)
        if rule is None:
            return False
        self.rules[rule_name] = replace(rule, min_confidence=float(value))
        return True

    # ---------- основной проход ----------

    def process(self, frame, detections: list[Detection], now: float | None = None) -> list[Detection]:
        """Возвращает детекции, прошедшие отбор правил (для отрисовки)."""
        now = time.monotonic() if now is None else now

        if self._last_cleanup is None:
            self._last_cleanup = now

        height, width = frame.shape[:2]
        frame_area = max(1, width * height)
        accepted: list[Detection] = []

        for rule in self.rules.values():
            groups = self._collect(rule, frame, detections, frame_area)
            keys = set(groups) | {k for (name, k) in self._state if name == rule.name}

            for key in keys:
                dets = groups.get(key, [])
                accepted.extend(dets)
                self._update(rule, key, dets, frame, frame_area, now)

            self.status[rule.name] = self._rule_status(rule)

        if now - self._last_cleanup >= self.track_ttl:
            self._cleanup(now)
            self._last_cleanup = now

        return accepted

    def _collect(self, rule, frame, detections, frame_area) -> dict[int, list[Detection]]:
        groups: dict[int, list[Detection]] = {}
        extra_filter = self.filters.get(rule.name)

        for det in detections:
            if rule.model_name and det.model_name != rule.model_name:
                continue
            if _norm(det.class_name) not in rule.classes:
                continue
            if det.confidence < rule.min_confidence:
                continue
            if rule.per_track and det.track_id is None:
                continue

            area = max(0, det.x2 - det.x1) * max(0, det.y2 - det.y1)
            if area / frame_area < rule.min_area_ratio:
                continue

            if extra_filter is not None and not extra_filter(frame, det):
                continue

            key = det.track_id if rule.per_track else 0
            groups.setdefault(key, []).append(det)

        return groups

    def _update(self, rule, key, dets, frame, frame_area, now) -> None:
        sk = (rule.name, key)
        observed = bool(dets)
        state = self._state.get(sk)

        if state is None:
            if not observed:
                return
            state = _KeyState(TemporalConfirm(rule.confirmation_n, rule.confirmation_m))
            self._state[sk] = state

        if observed:
            self._last_seen[sk] = now
            state.best = max(dets, key=lambda d: d.confidence)
            if state.first_seen is None:
                state.first_seen = now

        confirmed = state.confirmer.update(observed)

        if not confirmed:
            state.active = False
        elif not state.active:
            last_ts = self._last_event.get(sk)
            if last_ts is None or now - last_ts >= rule.cooldown_sec:
                state.active = True
                self._last_event[sk] = now
                self._emit(rule, state, dets, frame, frame_area, now)

        # В окне не осталось ни одной детекции: состояние можно забыть.
        # last_event хранится отдельно, поэтому cooldown не теряется.
        if not any(state.confirmer.window):
            self._state.pop(sk, None)

    # ---------- событие ----------

    def _emit(self, rule, state, dets, frame, frame_area, now) -> None:
        det = state.best
        area_ratio = max(0, det.x2 - det.x1) * max(0, det.y2 - det.y1) / frame_area
        latency = now - state.first_seen if state.first_seen is not None else 0.0

        event = make_event(
            event_type=rule.event_type,
            camera_id=self.camera_id,
            track_id=det.track_id,
            confidence=det.confidence,
            bbox=(det.x1, det.y1, det.x2, det.y2),
            point=((det.x1 + det.x2) / 2, (det.y1 + det.y2) / 2),
            details={
                "rule": rule.name,
                "model_name": det.model_name,
                "class_name": det.class_name,
                "threshold": rule.min_confidence,
                "confirmation": f"{rule.confirmation_n}/{rule.confirmation_m}",
                "latency_sec": round(latency, 3),
                "area_ratio": round(area_ratio, 5),
            },
        )

        logger.warning(
            "СОБЫТИЕ: %s, conf=%.2f, latency=%.2f с, area=%.3f",
            rule.event_type, det.confidence, latency, area_ratio,
        )

        self.events_total += 1
        self.last_latency[rule.name] = latency
        self.recent_events.append({
            "time": datetime.now(),
            "type": rule.event_type,
            "track_id": det.track_id,
        })

        # Evidence: кадр с рамками найденных объектов
        evidence = frame.copy()
        for item in (dets or [det]):
            draw_box(
                evidence, item.x1, item.y1, item.x2, item.y2,
                get_color(item.class_name), f"{item.class_name} {item.confidence:.2f}",
            )

        try:
            self.storage.save(event, frame=evidence)
        except Exception:
            logger.exception("Не удалось сохранить событие %s", rule.event_type)

    # ---------- служебное ----------

    def _rule_status(self, rule) -> dict:
        states = [s for (name, _), s in self._state.items() if name == rule.name]
        votes = max((sum(s.confirmer.window) for s in states), default=0)
        window = max((len(s.confirmer.window) for s in states), default=0)
        return {
            "votes": votes,
            "window": window,
            "n": rule.confirmation_n,
            "m": rule.confirmation_m,
            "active": any(s.active for s in states),
        }

    def _cleanup(self, now: float) -> None:
        """Забывает старые Track ID у per_track-правил."""
        for sk, seen in list(self._last_seen.items()):
            rule = self.rules.get(sk[0])
            if rule is None or not rule.per_track:
                continue
            if now - seen > self.track_ttl:
                self._state.pop(sk, None)
                self._last_event.pop(sk, None)
                self._last_seen.pop(sk, None)


# ---------------------------------------------------------------------------
# Сборка правил из configuration.yaml
# ---------------------------------------------------------------------------

def rules_from_config(config: dict, available_models=None) -> list[DetectionRule]:
    """
    Читает секции fire_smoke / spill / person_detected.
    available_models — имена включённых моделей: правила для выключенных пропускаются.
    """
    events_cfg = config.get("events", {})
    models_cfg = config.get("models", {})
    rules: list[DetectionRule] = []

    def model_ok(model: str) -> bool:
        return available_models is None or model in available_models

    def build(name, event_type, model, cls, cfg, default_conf, per_track=False, area=0.0):
        rules.append(DetectionRule(
            name=name,
            event_type=event_type,
            classes=frozenset([cls] if isinstance(cls, str) else cls),
            model_name=model,
            min_confidence=float(cfg.get("confidence", default_conf)),
            confirmation_n=int(cfg.get("confirmation_n", events_cfg.get("confirmation_n", 3))),
            confirmation_m=int(cfg.get("confirmation_m", events_cfg.get("confirmation_m", 5))),
            cooldown_sec=float(cfg.get("cooldown_sec", events_cfg.get("cooldown_sec", 10))),
            per_track=per_track,
            min_area_ratio=float(cfg.get("min_area_ratio", area)),
        ))

    fire_smoke = config.get("fire_smoke") or {}
    if model_ok("fire_smoke"):
        area = float(fire_smoke.get("min_area_ratio", 0.0))
        for cls, event_type, fallback in (
            ("fire", "fire_detected", models_cfg.get("fire_confidence", 0.5)),
            ("smoke", "smoke_detected", 0.5),
        ):
            cfg = fire_smoke.get(cls)
            if isinstance(cfg, dict) and cfg.get("enabled", True):
                build(cls, event_type, "fire_smoke", cls, cfg, fallback, area=area)

    spill = config.get("spill")
    if model_ok("spill") and isinstance(spill, dict) and spill.get("enabled", True):
        spill_classes = (models_cfg.get("spill") or {}).get("allowed_classes") or ["spill"]
        build("spill", "spill_detected", "spill", spill_classes, spill, 0.4)

    person = config.get("person_detected")
    if model_ok("general") and isinstance(person, dict) and person.get("enabled", True):
        build("person_detected", "person_detected", "general", "person", person,
              models_cfg.get("person_confidence", 0.5))

    return rules


def filters_from_config(config: dict) -> dict[str, DetectionFilter]:
    """Необязательные фильтры против ложных срабатываний (сейчас — цветовой для огня)."""
    filters: dict[str, DetectionFilter] = {}
    fire_cfg = (config.get("fire_smoke") or {}).get("fire")

    if isinstance(fire_cfg, dict):
        color = fire_cfg.get("color_check") or {}
        if color.get("enabled", False):
            filters["fire"] = make_fire_color_filter(float(color.get("min_ratio", 0.12)))

    return filters
