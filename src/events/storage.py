from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import cv2

logger = logging.getLogger(__name__)


def make_event(
    event_type: str,
    camera_id: str,
    track_id: int | None,
    confidence: float,
    bbox: tuple[int, int, int, int] | list[int] | None,
    point: tuple[float, float] | None,
    polygon: list | None = None,
    zone_id: str | None = None,
    details: dict | None = None,
) -> dict:
    """Единый формат события для ВСЕХ движков (зона, СИЗ и т.д.)."""
    event = {
        "event_id": str(uuid4()),
        "event_type": event_type,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "camera_id": camera_id,
        "confidence": round(float(confidence), 4),
        "track_id": track_id,
        "coordinates": {
            "x": point[0] if point is not None else None,
            "y": point[1] if point is not None else None,
            "bbox": [int(v) for v in bbox] if bbox is not None else None,
            "polygon": polygon,
        },
        "zone_id": zone_id,
        "snapshot": None,
        "status": "new",
    }

    if details:
        event["details"] = details

    return event


class NullStorage:
    """Заглушка: события не пишутся на диск (демо с --no-save, тесты)."""

    def save(self, event: dict, frame=None):
        return None

    def append(self, event: dict) -> None:
        return None

class MemoryStorage:
    """События только в памяти: для тестов и scripts/run_scenarios.py."""

    def __init__(self) -> None:
        self.events: list[dict] = []

    def save(self, event: dict, frame=None):
        if frame is not None:
            event["snapshot"] = "memory"
        self.events.append(event)
        return None

    def append(self, event: dict) -> None:
        self.events.append(event)

    def count(self, event_type: str) -> int:
        return sum(1 for e in self.events if e.get("event_type") == event_type)

    def clear(self) -> None:
        self.events.clear()



class EventStorage:
    """
    Хранилище событий.

    save()   -> events/YYYY/MM/DD/<event_id>/event.json (+ snapshot.jpg)
                и строка в индексе events/YYYY-MM-DD.jsonl
    append() -> только строка в индексе
    """

    def __init__(self, root: str = "events", retention_days: int = 30):
        self.root = Path(root)
        self.retention_days = retention_days

        self.root.mkdir(parents=True, exist_ok=True)
        self._purge_old()

    def _today_file(self) -> Path:
        return self.root / f"{datetime.now().date().isoformat()}.jsonl"

    def append(self, event: dict) -> None:
        """Добавляет событие в ежедневный JSONL-индекс."""
        line = json.dumps(event, ensure_ascii=False)

        with open(self._today_file(), "a", encoding="utf-8") as file:
            file.write(line + "\n")

        logger.info("Событие сохранено: %s", event.get("event_type") or event.get("type"))

    def save(self, event: dict, frame=None) -> Path:
        ts = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00"))
        event_dir = self.root / f"{ts:%Y}" / f"{ts:%m}" / f"{ts:%d}" / event["event_id"]
        event_dir.mkdir(parents=True, exist_ok=True)

        if frame is not None:
            snap = event_dir / "snapshot.jpg"
            cv2.imwrite(str(snap), frame)
            event["snapshot"] = str(snap.relative_to(self.root))

        with open(event_dir / "event.json", "w", encoding="utf-8") as file:
            json.dump(event, file, ensure_ascii=False, indent=2)

        self.append(event)
        return event_dir

        # ---------- чтение для REST API (этап 9) ----------

    def _event_dirs_newest_first(self):
        days = sorted(
            self.root.glob("[0-9][0-9][0-9][0-9]/[0-9][0-9]/[0-9][0-9]"), reverse=True
        )
        for day_dir in days:
            for event_dir in day_dir.iterdir():
                if (event_dir / "event.json").is_file():
                    yield event_dir

    @staticmethod
    def _read_event(event_dir: Path) -> dict | None:
        try:
            with open(event_dir / "event.json", "r", encoding="utf-8") as file:
                return json.load(file)
        except (OSError, ValueError):
            logger.exception("Не удалось прочитать %s", event_dir)
            return None

    def list_events(
            self,
            limit: int = 50,
            event_type: str | None = None,
            status: str | None = None,
            since: str | None = None,
    ) -> list[dict]:
        """Последние события (новые сверху). since — ISO-время, status — new/delivered."""
        events: list[dict] = []

        for event_dir in self._event_dirs_newest_first():
            event = self._read_event(event_dir)
            if event is None:
                continue
            if event_type and event.get("event_type") != event_type:
                continue
            if status and event.get("status") != status:
                continue
            if since and event.get("timestamp", "") < since:
                continue
            events.append(event)

        events.sort(key=lambda e: e.get("timestamp", ""), reverse=True)
        return events[: max(1, limit)]

    def event_dir(self, event_id: str) -> Path | None:
        """Папка события по его ID (None, если нет). Защита от «../» в ID."""
        if not event_id or any(ch in event_id for ch in "/\\."):
            return None
        matches = list(self.root.glob(f"*/*/*/{event_id}"))
        return matches[0] if matches else None

    def get_event(self, event_id: str) -> dict | None:
        folder = self.event_dir(event_id)
        return self._read_event(folder) if folder is not None else None

    def snapshot_path(self, event_id: str) -> Path | None:
        folder = self.event_dir(event_id)
        if folder is None:
            return None
        path = folder / "snapshot.jpg"
        return path if path.is_file() else None

    def mark_status(self, event_id: str, status: str) -> dict | None:
        """Меняет status в event.json (new -> delivered). Возвращает обновлённое событие."""
        folder = self.event_dir(event_id)
        event = self._read_event(folder) if folder is not None else None
        if event is None:
            return None

        event["status"] = status
        with open(folder / "event.json", "w", encoding="utf-8") as file:
            json.dump(event, file, ensure_ascii=False, indent=2)
        return event

    def count_by_status(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for event_dir in self._event_dirs_newest_first():
            event = self._read_event(event_dir)
            if event is not None:
                key = event.get("status", "new")
                counts[key] = counts.get(key, 0) + 1
        return counts

    def disk_usage_mb(self) -> float:
        total = sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file())
        return round(total / (1024 * 1024), 2)

    def _purge_old(self) -> None:
        """Удаляет JSONL-индексы и папки YYYY/MM/DD старше retention_days."""
        if self.retention_days <= 0:
            return

        cutoff = datetime.now().date() - timedelta(days=self.retention_days)

        for file_path in self.root.glob("*.jsonl"):
            try:
                file_date = datetime.strptime(file_path.stem, "%Y-%m-%d").date()
                if file_date < cutoff:
                    file_path.unlink()
                    logger.info("Удалён старый файл событий: %s", file_path)
            except ValueError:
                continue
            except OSError:
                logger.exception("Не удалось удалить старый файл: %s", file_path)

        for day_dir in self.root.glob("[0-9][0-9][0-9][0-9]/[0-9][0-9]/[0-9][0-9]"):
            try:
                day = datetime.strptime(
                    f"{day_dir.parent.parent.name}-{day_dir.parent.name}-{day_dir.name}",
                    "%Y-%m-%d",
                ).date()
                if day < cutoff:
                    shutil.rmtree(day_dir)
                    logger.info("Удалена папка старых событий: %s", day_dir)
            except ValueError:
                continue
            except OSError:
                logger.exception("Не удалось удалить папку: %s", day_dir)




# import cv2
# import re
# import json
# import logging
# from datetime import datetime, timedelta, timezone
# from pathlib import Path
#
# logger = logging.getLogger(__name__)
#
#
# class EventStorage:
#     """
#     Хранилище событий системы мониторинга.
#
#     Каждое событие сохраняется отдельной строкой
#     в JSONL-файл текущей даты.
#     """
#
#     def __init__(self, root: str = "events", retention_days: int = 30):
#         self.root = Path(root)
#         self.retention_days = retention_days
#
#         # Создаём директорию для событий, если её нет.
#         self.root.mkdir(parents=True, exist_ok=True)
#
#         # Удаляем старые файлы при создании хранилища.
#         self._purge_old()
#
#     def _today_file(self) -> Path:
#         """
#         Возвращает путь к JSONL-файлу текущей даты.
#         Например: events/2026-11-01.jsonl
#         """
#         today = datetime.now().date().isoformat()
#         return self.root / f"{today}.jsonl"
#
#     def append(self, event: dict) -> None:
#         """Добавляет событие в ежедневный JSONL-файл."""
#
#         line = json.dumps(
#             event,
#             ensure_ascii=False,
#         )
#
#         with open(
#                 self._today_file(),
#                 "a",
#                 encoding="utf-8",
#         ) as file:
#             file.write(line + "\n")
#
#         logger.info(
#             "Событие сохранено: %s",
#             event.get("type"),
#         )
#
#     def save(self, event: dict, frame=None) -> Path:
#         ts = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00"))
#         event_dir = self.root / f"{ts:%Y}" / f"{ts:%m}" / f"{ts:%d}" / event["event_id"]
#         event_dir.mkdir(parents=True, exist_ok=True)
#
#         if frame is not None:
#             snap = event_dir / "snapshot.jpg"
#             cv2.imwrite(str(snap), frame)
#             event["snapshot"] = str(snap.relative_to(self.root))
#
#         with open(event_dir / "event.json", "w", encoding="utf-8") as f:
#             json.dump(event, f, ensure_ascii=False, indent=2)
#
#         return event_dir
#
#     def _purge_old(self) -> None:
#         """
#         Удаляет JSONL-файлы старше retention_days.
#         """
#         if self.retention_days <= 0:
#             return
#
#         cutoff_date = (
#             datetime.now().date() -
#             timedelta(days=self.retention_days)
#         )
#
#         for file_path in self.root.glob("*.jsonl"):
#             try:
#                 file_date = datetime.strptime(
#                     file_path.stem,
#                     "%Y-%m-%d"
#                 ).date()
#
#                 if file_date < cutoff_date:
#                     file_path.unlink()
#                     logger.info(
#                         "Удалён старый файл событий: %s",
#                         file_path
#                     )
#
#             except ValueError:
#                 # Пропускаем файлы с именами,
#                 # не соответствующими формату даты.
#                 continue
#
#             except OSError:
#                 logger.exception(
#                     "Не удалось удалить старый файл: %s",
#                     file_path
#                 )
