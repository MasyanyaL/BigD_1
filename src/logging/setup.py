"""Четыре журнала с ротацией: application, AI events, camera errors, system monitor.

Раздельные файлы получаются за счёт имён логгеров (logging.getLogger(__name__)):
  src.events.*, src.analytics.*  -> logs/ai_events.log
  src.capture.* (WARNING и выше) -> logs/camera_errors.log
  src.monitoring.*               -> logs/system_monitor.log
  всё остальное и всё вместе     -> logs/application.log

Запускайте проект из корня (python -m src.scripts): так `import logging`
в проекте остаётся стандартным модулем, а не пакетом src/logging.
"""
from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"
_MARK = "_vision_handler"


class PrefixFilter(logging.Filter):
    """Пропускает записи только от логгеров с заданными префиксами имени."""

    def __init__(self, prefixes) -> None:
        super().__init__()
        self.prefixes = tuple(prefixes)

    def filter(self, record: logging.LogRecord) -> bool:
        return record.name.startswith(self.prefixes)


def teardown_logging() -> None:
    """Убирает обработчики, добавленные setup_logging (повторный вызов безопасен)."""
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, _MARK, False):
            root.removeHandler(handler)
            handler.close()


def setup_logging(config: dict | None = None, console: bool = True) -> Path:
    """Настраивает журналы по секции logging: из configuration.yaml. Возвращает папку логов."""
    cfg = (config or {}).get("logging") or {}
    log_dir = Path(cfg.get("dir", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)

    level = getattr(logging, str(cfg.get("level", "INFO")).upper(), logging.INFO)
    max_bytes = int(cfg.get("max_bytes", 5_000_000))
    backups = int(cfg.get("backup_count", 5))
    formatter = logging.Formatter(FORMAT)

    teardown_logging()
    root = logging.getLogger()
    root.setLevel(level)

    def add(handler: logging.Handler, level_: int, prefixes=None) -> None:
        handler.setLevel(level_)
        handler.setFormatter(formatter)
        if prefixes:
            handler.addFilter(PrefixFilter(prefixes))
        setattr(handler, _MARK, True)
        root.addHandler(handler)

    def file_handler(name: str) -> RotatingFileHandler:
        return RotatingFileHandler(
            log_dir / name, maxBytes=max_bytes, backupCount=backups, encoding="utf-8"
        )

    add(file_handler("application.log"), level)
    add(file_handler("ai_events.log"), level, ("src.events", "src.analytics"))
    add(file_handler("camera_errors.log"), logging.WARNING, ("src.capture",))
    add(file_handler("system_monitor.log"), level, ("src.monitoring",))

    if console:
        add(logging.StreamHandler(sys.stderr), level)

    return log_dir
