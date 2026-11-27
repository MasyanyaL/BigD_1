"""Три этапа демонстрации. Каждый этап = «что показать на кадре + строки панели».

Все модели, пороги и зоны берутся из PipelineBuilder (то есть из configuration.yaml).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import cv2

from src.scripts import panel as colors
from src.inference.types import Detection
from src.inference.vizualization import draw_box, draw_detections, get_color
from src.pipeline.factory import PipelineBuilder
from src.zones.geometry import draw_polygon, normalize_to_pixels

GREEN = (0, 200, 0)
YELLOW = (0, 215, 255)
RED = (0, 0, 255)
GRAY = (150, 150, 150)
ORANGE = (0, 165, 255)


@dataclass
class StageOutput:
    image: object
    rows: list[tuple] = field(default_factory=list)


def _format_events(engines) -> list[str]:
    """Последние события нескольких движков, новые сверху."""
    items = [e for engine in engines for e in engine.recent_events]
    items.sort(key=lambda e: e["time"], reverse=True)
    return [f"{e['time']:%H:%M:%S} {e['type']} #{e['track_id']}" for e in items[:6]]


class Stage:
    key = ""
    title = ""

    def __init__(self, builder: PipelineBuilder) -> None:
        self.builder = builder

    def enter(self) -> None:
        """Тяжёлая инициализация (загрузка моделей). Вызывается при выборе этапа."""

    def reset(self) -> None:
        """Сброс состояния (перезапуск видео)."""

    def process(self, frame, ts: float) -> StageOutput:
        raise NotImplementedError

    def recent_events(self) -> list[str]:
        return []


class ModelsStage(Stage):
    """Этап 4: агрегатор — кадр последовательно проходит все модели."""

    key = "models"
    title = "Models (aggregator)"

    def enter(self) -> None:
        self.aggregator = self.builder.aggregator()

    def process(self, frame, ts: float) -> StageOutput:
        detections = self.aggregator.predict(frame)
        image = draw_detections(frame, detections, show_track=False)

        rows: list[tuple] = [("Detections", str(len(detections)))]

        rows.append(("Models", ""))
        for name in self.aggregator.detectors:
            count = self.aggregator.last_counts.get(name, 0)
            ms = self.aggregator.last_timings_ms.get(name, 0.0)
            rows.append((name, f"{count} obj  {ms:.0f} ms", colors.FG if count else colors.DIM))

        classes = Counter(d.class_name for d in detections)
        if classes:
            rows.append(("Classes", ""))
            for class_name, count in classes.most_common(8):
                rows.append((class_name, str(count)))

        return StageOutput(image, rows)


class TrackingStage(Stage):
    """Этап 5: ByteTrack + ROI + event logic (трекер отделён от EventEngine)."""

    key = "tracking"
    title = "Tracking + ROI + events"

    def enter(self) -> None:
        self.detector = self.builder.detector("general", tracking=True)
        self.engines = self.builder.event_engines()
        self.zones_norm = self.builder.zones_norm()
        self.reset()

    def reset(self) -> None:
        self.detector.reset_tracking()
        for engine in self.engines.values():
            engine.reset()

    def process(self, frame, ts: float) -> StageOutput:
        height, width = frame.shape[:2]

        # 1. Детекция + Track ID (трекер)
        detections = self.detector.predict(frame)

        # 2. Аналитика: track_id + полигон + время (EventEngine)
        image = frame.copy()
        zone_rows: list[tuple] = []
        active_ids: set[int] = set()
        inside_ids: set[int] = set()

        for zone_id, polygon_norm in self.zones_norm.items():
            polygon_px = normalize_to_pixels(polygon_norm, width, height)
            engine = self.engines[zone_id]
            engine.process(detections, polygon_px, frame, now=ts)

            active_ids |= engine.active_events
            inside_ids |= engine.inside_now

            draw_polygon(
                image, polygon_px,
                color=RED if engine.active_events else ORANGE,
                fill_alpha=0.12 if engine.active_events else 0.0,
                label=zone_id,
            )

            zone_rows.append((zone_id, f"events: {engine.events_total}",
                              colors.BAD if engine.active_events else colors.FG))

        # 3. Отрисовка: цвет рамки = состояние трека
        track_rows: list[tuple] = []
        states = {}
        for engine in self.engines.values():
            for tid, state in engine.track_states().items():
                if tid not in states or state["inside"]:
                    states[tid] = state

        for det in detections:
            tid = det.track_id

            if tid is None:
                color = GRAY
                label = f"{det.class_name} {det.confidence:.2f}"
            else:
                color = RED if tid in active_ids else YELLOW if tid in inside_ids else GREEN
                label = f"#{tid} {det.class_name} {det.confidence:.2f}"

            draw_box(image, det.x1, det.y1, det.x2, det.y2, color, label)
            cv2.circle(image, det.bottom_center, 4, color, -1)

        for tid in sorted(states)[:8]:
            state = states[tid]
            if not state["inside"]:
                track_rows.append((f"ID {tid}", "outside", colors.DIM))
            else:
                text = f"inside {state['votes']}/{state['window']}"
                if state["active"]:
                    track_rows.append((f"ID {tid}", text + "  EVENT", colors.BAD))
                else:
                    track_rows.append((f"ID {tid}", text, colors.WARN))

        tracked = sum(1 for d in detections if d.track_id is not None)
        rows: list[tuple] = [
            ("Objects", f"{len(detections)}  (tracked {tracked})"),
            ("Zones", ""),
            *zone_rows,
            ("Tracks", ""),
            *(track_rows or [("-", "no tracks", colors.DIM)]),
        ]

        engine = next(iter(self.engines.values()), None)
        if engine is not None:
            rows.append(("Rule", f"{engine.n} of {engine.m} frames inside", colors.DIM))

        return StageOutput(image, rows)

    def recent_events(self) -> list[str]:
        return _format_events(self.engines.values())


class PPEStage(Stage):
    """Этап 6: person -> crop -> PPE-модель, событие по правилу n из m."""

    key = "ppe"
    title = "PPE control"

    def enter(self) -> None:
        self.detector = self.builder.detector("general", tracking=True)
        self.engine = self.builder.ppe_engine()
        self.reset()

    def reset(self) -> None:
        self.detector.reset_tracking()
        self.engine.reset()

    def process(self, frame, ts: float) -> StageOutput:
        persons: list[Detection] = [
            d for d in self.detector.predict(frame) if d.class_name == "person"
        ]
        ppe_detections = self.engine.process(frame, persons, now=ts)

        image = frame.copy()
        rows: list[tuple] = [("Persons", str(len(persons))), ("People", "")]

        for person in persons:
            tid = person.track_id
            status = self.engine.status.get(tid) if tid is not None else None
            label = f"#{tid}" if tid is not None else "person"

            if status is None:
                color, label = GRAY, f"{label} no PPE check"
            elif not status["eligible"]:
                color, label = GRAY, f"{label} skip: {status['reason']}"
                rows.append((f"ID {tid}", f"skip: {status['reason']}", colors.DIM))
            else:
                helmet, vest = status["helmet"], status["vest"]
                problems = []
                suspect = False

                for name, info in (("HELMET", helmet), ("VEST", vest)):
                    if info["violation"]:
                        problems.append(f"NO {name}")
                    elif info["votes"] > 0:
                        suspect = True

                if problems:
                    color, label = RED, f"{label} " + " + ".join(problems)
                elif suspect:
                    color, label = YELLOW, f"{label} checking..."
                else:
                    color, label = GREEN, f"{label} OK"

                def fmt(tag: str, info: dict) -> str:
                    return f"{tag} {info['votes']}/{info['window']}{'!' if info['violation'] else ''}"

                rows.append((
                    f"ID {tid}",
                    f"{fmt('H', helmet)}  {fmt('V', vest)}",
                    colors.BAD if problems else colors.WARN if suspect else colors.OK,
                ))

            draw_box(image, person.x1, person.y1, person.x2, person.y2, color, label)

        for det in ppe_detections:
            draw_box(image, det.x1, det.y1, det.x2, det.y2,
                     get_color(det.class_name), f"{det.class_name} {det.confidence:.2f}",
                     thickness=1, font_scale=0.4)

        rows.append(("Rule", f"{self.engine.confirmation_n}/{self.engine.confirmation_m} checks",
                     colors.DIM))
        rows.append(("H/V", "n/m = no helmet/vest, ! = violation", colors.DIM))
        rows.append(("Violations", str(self.engine.events_total)))

        return StageOutput(image, rows)

    def recent_events(self) -> list[str]:
        return _format_events([self.engine])


STAGES = {cls.key: cls for cls in (ModelsStage, TrackingStage, PPEStage)}

