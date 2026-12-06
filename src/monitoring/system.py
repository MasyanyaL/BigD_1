from __future__ import annotations

import logging
import shutil
import subprocess
import threading

import psutil

logger = logging.getLogger(__name__)


def read_temperature() -> float | None:
    """Максимальная температура датчиков, °C. На Windows psutil датчиков не даёт -> None."""
    getter = getattr(psutil, "sensors_temperatures", None)
    if getter is None:
        return None
    try:
        values = [
            entry.current
            for entries in (getter() or {}).values()
            for entry in entries
            if entry.current is not None
        ]
    except Exception:
        return None
    return round(max(values), 1) if values else None


def read_gpu() -> dict | None:
    """Загрузка/память/температура первой NVIDIA GPU через nvidia-smi (None, если её нет)."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, check=True,
        ).stdout.strip().splitlines()[0]
        util, used, total, temp = [float(x) for x in out.split(",")]
        return {"util_percent": util, "mem_used_mb": used, "mem_total_mb": total, "temperature_c": temp}
    except Exception:
        return None


class SystemMonitor:
    """Срез состояния вычислителя: CPU, RAM, диск, температура, GPU."""

    def __init__(self, disk_path: str = ".") -> None:
        self.disk_path = disk_path
        self.process = psutil.Process()
        psutil.cpu_percent(interval=None)   # первый вызов всегда 0.0 - «прогреваем»

    def snapshot(self) -> dict:
        memory = psutil.virtual_memory()
        disk = shutil.disk_usage(self.disk_path)
        return {
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_percent": memory.percent,
            "ram_used_mb": round(memory.used / 1024 / 1024),
            "process_rss_mb": round(self.process.memory_info().rss / 1024 / 1024),
            "disk_free_gb": round(disk.free / 1024 ** 3, 1),
            "disk_used_percent": round(disk.used / disk.total * 100, 1),
            "temperature_c": read_temperature(),
            "gpu": read_gpu(),
        }


class SystemMonitorThread(threading.Thread):
    """Раз в interval_sec пишет срез в system_monitor.log и в RuntimeState. Поток не умирает от ошибок."""

    def __init__(
        self,
        monitor: SystemMonitor,
        state=None,
        interval_sec: float = 10.0,
        temp_warn_c: float = 85.0,
        disk_warn_gb: float = 1.0,
    ) -> None:
        super().__init__(name="system-monitor", daemon=True)
        self.monitor = monitor
        self.state = state
        self.interval_sec = interval_sec
        self.temp_warn_c = temp_warn_c
        self.disk_warn_gb = disk_warn_gb
        self._disk_low = False
        self._stop_event = threading.Event()

    def _tick(self) -> None:
        snap = self.monitor.snapshot()
        if self.state is not None:
            self.state.set_system(snap)

        fps = getattr(self.state, "fps", None)
        logger.info(
            "FPS %s CPU %.0f%% RAM %.0f%% (процесс %d МБ) диск свободно %.1f ГБ температура %s GPU %s",
            "-" if fps is None else f"{fps:.1f}",
            snap["cpu_percent"], snap["ram_percent"], snap["process_rss_mb"],
            snap["disk_free_gb"], snap["temperature_c"], snap["gpu"],
        )

        temp = snap["temperature_c"]
        if temp is not None and temp >= self.temp_warn_c:
            logger.warning("Высокая температура %.1f °C: возможен thermal throttling", temp)

        if snap["disk_free_gb"] < self.disk_warn_gb:
            if not self._disk_low:
                logger.critical("Мало места на диске: %.1f ГБ", snap["disk_free_gb"])
            self._disk_low = True
        elif self._disk_low:
            logger.info("Место на диске восстановлено: %.1f ГБ", snap["disk_free_gb"])
            self._disk_low = False

    def run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._tick()
            except Exception:
                logger.exception("Ошибка в потоке мониторинга")
            self._stop_event.wait(self.interval_sec)

    def stop(self) -> None:
        self._stop_event.set()

