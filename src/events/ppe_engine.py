from __future__ import annotations

import logging
import time
from collections import deque
from datetime import datetime

from src.analytics.ppe import PPEAnalyzer
from src.events.storage import EventStorage, make_event
from src.events.temporal import TemporalConfirm
from src.inference.types import Detection

logger = logging.getLogger(__name__)


class PPEEventEngine:
    """
    Проверка каски и жилета с временным подтверждением.

    Для каждой пары (Track ID, тип СИЗ) ведётся скользящее окно из m проверок.
    Нарушение подтверждается, если "СИЗ нет" хотя бы в n из последних m
    проверок. Одна ошибка детектора окно не сбрасывает — это и есть
    защита от события по одному кадру.

    Если человек слишком мал / crop размыт — проверка не засчитывается ни как
    "есть СИЗ", ни как "нет СИЗ" (окно не меняется).
    """

    VIOLATIONS = {
        "helmet": "ppe_helmet_missing",
        "vest": "ppe_vest_missing",
    }

    def __init__(
        self,
        config: dict,
        analyzer: PPEAnalyzer,
        storage=None,
    ) -> None:
        ppe_cfg = config.get("ppe", {})
        events_cfg = config.get("events", {})

        self.analyzer = analyzer
        self.camera_id = config.get("camera", {}).get("id", "cam_unknown")

        self.confirmation_n = int(
            ppe_cfg.get("confirmation_n", events_cfg.get("confirmation_n", 3))
        )
        self.confirmation_m = int(
            ppe_cfg.get("confirmation_m", events_cfg.get("confirmation_m", 5))
        )
        # Проверяем здесь, а не при первом событии
        TemporalConfirm(n=self.confirmation_n, m=self.confirmation_m)

        self.cooldown_sec = float(
            ppe_cfg.get("cooldown_sec", events_cfg.get("cooldown_sec", 10))
        )
        self.track_ttl_sec = float(events_cfg.get("track_ttl_sec", 60))
        self.analyze_every = max(1, int(ppe_cfg.get("analyze_every_n_frames", 1)))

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

        self.reset()

    def reset(self) -> None:
        """Очищает всё состояние (например, при перезапуске видео)."""
        # Ключ: (Track ID, тип нарушения)
        self.confirmers: dict[tuple[int, str], TemporalConfirm] = {}
        self.active_violations: set[tuple[int, str]] = set()
        self.last_event_time: dict[tuple[int, str], float] = {}
        self.last_seen: dict[int, float] = {}

        # track_id -> состояние последней проверки (для отображения)
        self.status: dict[int, dict] = {}

        self._frame_counter = 0
        self._cached_detections: list[Detection] = []
        self._last_cleanup: float | None = None

    def _get_confirmer(self, track_id: int, violation: str) -> TemporalConfirm:
        key = (track_id, violation)

        if key not in self.confirmers:
            self.confirmers[key] = TemporalConfirm(
                n=self.confirmation_n,
                m=self.confirmation_m,
            )

        return self.confirmers[key]

    def process(
        self,
        frame,
        persons: list[Detection],
        now: float | None = None,
    ) -> list[Detection]:
        """
        Проверяет СИЗ всех людей. Возвращает PPE-детекции в координатах
        исходного кадра (для отрисовки). now — время кадра в секундах.
        """
        now = time.monotonic() if now is None else now

        if self._last_cleanup is None:
            self._last_cleanup = now

        self._frame_counter += 1

        # Пропускаемые кадры: показываем результат последней проверки
        if (self._frame_counter - 1) % self.analyze_every != 0:
            return list(self._cached_detections)

        all_ppe_detections: list[Detection] = []
        new_status: dict[int, dict] = {}

        for person in persons:
            if person.class_name != "person":
                continue

            if person.track_id is None:
                logger.debug("Пропуск PPE: у человека отсутствует Track ID")
                continue

            track_id = person.track_id
            self.last_seen[track_id] = now

            analysis = self.analyzer.analyze(frame, person)

            # Человек слишком мал / crop плохой: отсутствие СИЗ не считаем.
            if not analysis.eligible:
                new_status[track_id] = {
                    "eligible": False,
                    "reason": analysis.reason,
                    "height": analysis.person_height,
                }
                continue

            all_ppe_detections.extend(analysis.detections)

            row = {
                "eligible": True,
                "reason": "ok",
                "height": analysis.person_height,
                "has_helmet": analysis.has_helmet,
                "has_vest": analysis.has_vest,
            }

            observations = {
                "helmet": not analysis.has_helmet,
                "vest": not analysis.has_vest,
            }

            for violation, is_missing in observations.items():
                key = (track_id, violation)
                confirmer = self._get_confirmer(track_id, violation)
                confirmed = confirmer.update(is_missing)

                # Окно НЕ сбрасываем при "СИЗ найдено": иначе одна случайная
                # детекция обнуляла бы накопленные n из m.
                if not confirmed:
                    # За окно набралось меньше n "нет СИЗ" — нарушение снято.
                    self.active_violations.discard(key)
                elif key not in self.active_violations:
                    last_ts = self.last_event_time.get(key)
                    cooled_down = (
                        last_ts is None or now - last_ts >= self.cooldown_sec
                    )

                    if cooled_down:
                        self.active_violations.add(key)
                        self.last_event_time[key] = now
                        self.emit_event(person, violation, analysis, frame)

                row[violation] = {
                    "votes": sum(confirmer.window),
                    "window": len(confirmer.window),
                    "violation": key in self.active_violations,
                }

            new_status[track_id] = row

        self.status = new_status
        self._cached_detections = all_ppe_detections

        if now - self._last_cleanup >= self.track_ttl_sec:
            self._cleanup(now)
            self._last_cleanup = now

        return all_ppe_detections

    def emit_event(
        self,
        person: Detection,
        violation: str,
        analysis,
        frame=None,
    ) -> None:
        event_type = self.VIOLATIONS[violation]

        event = make_event(
            event_type=event_type,
            camera_id=self.camera_id,
            track_id=person.track_id,
            confidence=person.confidence,
            bbox=(person.x1, person.y1, person.x2, person.y2),
            point=((person.x1 + person.x2) / 2, person.y2),
            details={
                "model_name": "ppe",
                "person_height": analysis.person_height,
                "confirmation": f"{self.confirmation_n}/{self.confirmation_m}",
                "ppe_detections": [
                    {
                        "class_name": det.class_name,
                        "confidence": round(det.confidence, 4),
                        "bbox": [det.x1, det.y1, det.x2, det.y2],
                    }
                    for det in analysis.detections
                ],
            },
        )

        logger.warning("PPE НАРУШЕНИЕ: %s, track_id=%s", event_type, person.track_id)

        self.events_total += 1
        self.recent_events.append({
            "time": datetime.now(),
            "type": event_type,
            "track_id": person.track_id,
        })

        try:
            self.storage.save(event, frame=frame)
        except Exception:
            logger.exception("Не удалось сохранить PPE-событие")

    def _cleanup(self, now: float) -> None:
        stale_tracks = {
            track_id
            for track_id, last_seen in self.last_seen.items()
            if now - last_seen > self.track_ttl_sec
        }

        for track_id in stale_tracks:
            self.last_seen.pop(track_id, None)

        if not stale_tracks:
            return

        self.confirmers = {k: v for k, v in self.confirmers.items() if k[0] not in stale_tracks}
        self.active_violations = {k for k in self.active_violations if k[0] not in stale_tracks}
        self.last_event_time = {k: v for k, v in self.last_event_time.items() if k[0] not in stale_tracks}

        logger.debug("Очищено PPE-треков: %d", len(stale_tracks))




# from __future__ import annotations
#
# import logging
# import time
# from datetime import datetime, timezone
#
# from src.analytics.ppe import PPEAnalyzer
# from src.events.storage import EventStorage
# from src.events.temporal import TemporalConfirm
# from src.inference.types import Detection
#
# logger = logging.getLogger(__name__)
#
#
# def _utcnow_iso() -> str:
#     return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
#
#
# class PPEEventEngine:
#     """Проверка каски и жилета с временным подтверждением."""
#
#     VIOLATIONS = {
#         "helmet": "ppe_helmet_missing",
#         "vest": "ppe_vest_missing",
#     }
#
#     def __init__(
#         self,
#         config: dict,
#         analyzer: PPEAnalyzer,
#     ) -> None:
#         ppe_cfg = config.get("ppe", {})
#         events_cfg = config.get("events", {})
#         storage_cfg = config.get("storage", {})
#
#         self.analyzer = analyzer
#
#         self.confirmation_n = int(
#             ppe_cfg.get(
#                 "confirmation_n",
#                 events_cfg.get("confirmation_n", 3),
#             )
#         )
#         self.confirmation_m = int(
#             ppe_cfg.get(
#                 "confirmation_m",
#                 events_cfg.get("confirmation_m", 5),
#             )
#         )
#
#         self.cooldown_sec = float(
#             ppe_cfg.get("cooldown_sec", 10)
#         )
#         self.track_ttl_sec = float(
#             events_cfg.get("track_ttl_sec", 60)
#         )
#
#         self.storage = EventStorage(
#             root=storage_cfg.get("root", "events"),
#             retention_days=int(
#                 storage_cfg.get("retention_days", 30)
#             ),
#         )
#
#         # Ключ словаря: (Track ID, тип нарушения).
#         self.confirmers: dict[
#             tuple[int, str], TemporalConfirm
#         ] = {}
#
#         self.active_violations: set[
#             tuple[int, str]
#         ] = set()
#
#         self.last_event_time: dict[
#             tuple[int, str], float
#         ] = {}
#
#         self.last_seen: dict[int, float] = {}
#
#         self._last_cleanup = time.monotonic()
#
#     def _get_confirmer(
#         self,
#         track_id: int,
#         violation: str,
#     ) -> TemporalConfirm:
#         key = (track_id, violation)
#
#         if key not in self.confirmers:
#             self.confirmers[key] = TemporalConfirm(
#                 n=self.confirmation_n,
#                 m=self.confirmation_m,
#             )
#
#         return self.confirmers[key]
#
#     def process(
#         self,
#         frame,
#         persons: list[Detection],
#     ) -> list[Detection]:
#         """
#         Проверяет СИЗ всех обнаруженных людей.
#
#         Возвращает PPE-детекции в координатах исходного кадра,
#         чтобы их можно было отобразить поверх видео.
#         """
#
#         now = time.monotonic()
#         all_ppe_detections: list[Detection] = []
#
#         for person in persons:
#             if person.class_name != "person":
#                 continue
#
#             if person.track_id is None:
#                 logger.debug(
#                     "Пропуск PPE: у человека отсутствует Track ID"
#                 )
#                 continue
#
#             track_id = person.track_id
#             self.last_seen[track_id] = now
#
#             analysis = self.analyzer.analyze(frame, person)
#
#             # Если человек слишком мал или crop некорректен,
#             # не считаем отсутствие СИЗ нарушением.
#             if not analysis.eligible:
#                 continue
#
#             all_ppe_detections.extend(analysis.detections)
#
#             observations = {
#                 "helmet": not analysis.has_helmet,
#                 "vest": not analysis.has_vest,
#             }
#
#             for violation, is_missing in observations.items():
#                 key = (track_id, violation)
#                 confirmer = self._get_confirmer(
#                     track_id,
#                     violation,
#                 )
#
#                 confirmed = confirmer.update(is_missing)
#
#                 # Если СИЗ снова обнаружено, сбрасываем
#                 # накопленное подтверждение и активное нарушение.
#                 if not is_missing:
#                     confirmer.reset()
#                     self.active_violations.discard(key)
#                     continue
#
#                 if not confirmed or key in self.active_violations:
#                     continue
#
#                 last_ts = self.last_event_time.get(key, 0.0)
#
#                 if now - last_ts < self.cooldown_sec:
#                     continue
#
#                 self.active_violations.add(key)
#                 self.last_event_time[key] = now
#
#                 self.emit_event(
#                     person=person,
#                     violation=violation,
#                     analysis=analysis,
#                 )
#
#         if now - self._last_cleanup >= self.track_ttl_sec:
#             self._cleanup(now)
#             self._last_cleanup = now
#
#         return all_ppe_detections
#
#     def emit_event(
#         self,
#         person: Detection,
#         violation: str,
#         analysis,
#     ) -> None:
#         event_type = self.VIOLATIONS[violation]
#
#         event = {
#             "ts": _utcnow_iso(),
#             "type": event_type,
#             "track_id": person.track_id,
#             "person_bbox": [
#                 person.x1,
#                 person.y1,
#                 person.x2,
#                 person.y2,
#             ],
#             "person_confidence": round(
#                 person.confidence,
#                 4,
#             ),
#             "person_height": analysis.person_height,
#             "ppe_detections": [
#                 {
#                     "class_name": det.class_name,
#                     "confidence": round(det.confidence, 4),
#                     "bbox": [
#                         det.x1,
#                         det.y1,
#                         det.x2,
#                         det.y2,
#                     ],
#                 }
#                 for det in analysis.detections
#             ],
#             "model_name": "ppe",
#             "confirmation": (
#                 f"{self.confirmation_n}/{self.confirmation_m}"
#             ),
#         }
#
#         logger.warning(
#             "PPE НАРУШЕНИЕ: %s, track_id=%s",
#             event_type,
#             person.track_id,
#         )
#
#         try:
#             self.storage.append(event)
#         except Exception:
#             logger.exception(
#                 "Не удалось сохранить PPE-событие"
#             )
#
#     def _cleanup(self, now: float) -> None:
#         stale_tracks = [
#             track_id
#             for track_id, last_seen in self.last_seen.items()
#             if now - last_seen > self.track_ttl_sec
#         ]
#
#         for track_id in stale_tracks:
#             self.last_seen.pop(track_id, None)
#
#             for key in list(self.confirmers):
#                 if key[0] == track_id:
#                     self.confirmers.pop(key, None)
#
#             self.active_violations = {
#                 key
#                 for key in self.active_violations
#                 if key[0] != track_id
#             }
#
#             for key in list(self.last_event_time):
#                 if key[0] == track_id:
#                     self.last_event_time.pop(key, None)
#
#         if stale_tracks:
#             logger.debug(
#                 "Очищено PPE-треков: %d",
#                 len(stale_tracks),
#             )
