"""Мини-интерфейс демонстрации: один запуск — три этапа.

    python -m src.demo                       # этап 4, видео из конфига
    python -m src.demo --stage tracking
    python -m src.demo --stage ppe --source datav/workers.mp4

Клавиши: 1/2/3 — этап, SPACE — пауза, R — сначала, H — панель, S — скриншот, Q/Esc — выход.
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2

import cv2
import numpy as np

from src.capture.camera_monitor import CameraSupervisor
from src.capture.video_capture import VideoSource, resolve_source
from config import DEFAULT_CONFIG_PATH, load_config
from src.logging.setup import setup_logging
from src.scripts.panel import BAD, compose, draw_mini_overlay, render_panel
from src.scripts.stages import STAGES, Stage, StageOutput
from src.monitoring.fps import FPSMeter
from src.pipeline.factory import PipelineBuilder

logger = logging.getLogger(__name__)

WINDOW = "Industrial Vision - Demo"
STAGE_KEYS = {
    ord("1"): "models", ord("2"): "tracking", ord("3"): "ppe",
    ord("4"): "fire", ord("5"): "pipeline",
}
FOOTER = [
    "1 models 2 track 3 ppe 4 fire 5 all",
    "SPACE pause  R restart  X outage",
    "H panel  S screenshot  Q quit",
]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.demo",
        description="Industrial Vision: демонстрация этапов 4 (модели), 5 (трекинг), 6 (СИЗ)",
    )
    parser.add_argument("--stage", choices=list(STAGES), default="models")
    parser.add_argument("--source", default=None,
                        help="видеофайл, rtsp:// или индекс камеры (иначе demo.sources из конфига)")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--no-save", action="store_true", help="не записывать события на диск")
    parser.add_argument("--no-panel", action="store_true", help="без боковой панели")
    parser.add_argument("--once", action="store_true", help="не зацикливать видеофайл")
    return parser.parse_args(argv)


def resize_to_width(frame, max_width: int):
    height, width = frame.shape[:2]

    if max_width and width > max_width:
        return cv2.resize(frame, (max_width, int(height * max_width / width)))

    return frame


class DemoApp:
    def __init__(self, args: argparse.Namespace, config: dict,
                 builder: PipelineBuilder | None = None) -> None:
        self.args = args
        self.config = config
        self.builder = builder or PipelineBuilder(config, save_events=not args.no_save)
        self.stages: dict[str, Stage] = {key: cls(self.builder) for key, cls in STAGES.items()}

        self.max_width = int(config.get("video", {}).get("max_width", 1000))
        self.panel_width = int(config.get("demo", {}).get("panel_width", 320))
        self.reconnect_sec = float(config.get("camera", {}).get("reconnect_sec", 2.0))

        self.stage: Stage | None = None
        self.source: VideoSource | None = None
        self.video_fps = 0.0
        self.frame_delay = 0.0
        self.frame_idx = 0

        self.fps_meter = FPSMeter(window=30)
        self.paused = False
        self.show_panel = not args.no_panel
        self.canvas = None
        self.message = ""
        self.message_until = 0.0
        self._last_shape: tuple | None = None

    # ---------- источник и этапы ----------

    def source_for(self, stage_key: str):
        """--source > demo.sources.<этап> > camera.source."""
        value = (
            self.args.source
            or self.config.get("demo", {}).get("sources", {}).get(stage_key)
            or self.config.get("camera", {}).get("source")
        )
        if not value and value != 0:
            raise ValueError(
                f"Для этапа '{stage_key}' не задан источник видео: "
                f"укажите --source или demo.sources.{stage_key} в конфиге"
            )
        return resolve_source(value)

    def _open_source(self, stage_key: str) -> CameraSupervisor:
        video = VideoSource(self.source_for(stage_key), reconnect_sec=self.reconnect_sec)

        try:
            video.open()
        except Exception:
            if video.is_file:
                raise                      # нет файла — это ошибка конфигурации
            logger.warning("Камера недоступна при старте, будет переподключение")

        return CameraSupervisor(
            video,
            camera_id=self.config.get("camera", {}).get("id", "cam_unknown"),
            storage=self.builder.storage,
            reconnect_sec=self.reconnect_sec,
        )

    def switch_stage(self, key: str) -> bool:
        """Переключает этап. При ошибке остаётся на прежнем и показывает сообщение."""
        if self.stage is not None and self.stage.key == key:
            return True

        try:
            new_source = self._open_source(key)
            stage = self.stages[key]
            stage.enter()
        except Exception as exc:
            logger.exception("Не удалось запустить этап '%s'", key)
            self._notify(f"Stage '{key}': {type(exc).__name__}")
            return False

        if self.source is not None:
            self.source.close()

        self.source, self.stage = new_source, stage
        self.video_fps = new_source.fps
        self.frame_delay = 1.0 / self.video_fps if (new_source.is_file and self.video_fps > 0) else 0.0
        self.frame_idx = 0
        self.fps_meter = FPSMeter(window=30)
        logger.info("Этап: %s, источник: %s", stage.title, new_source.source)
        return True

    def _notify(self, text: str, seconds: float = 5.0) -> None:
        self.message = text
        self.message_until = time.monotonic() + seconds

    def _restart(self) -> None:
        assert self.source is not None and self.stage is not None
        self.source.restart()
        self.stage.reset()
        self.frame_idx = 0

    # ---------- кадр ----------

    def _render(self, output: StageOutput, frame_shape, proc_ms: float, fps: float) -> None:
        assert self.stage is not None and self.source is not None
        image = output.image
        height, width = image.shape[:2]

        total = self.source.frame_count
        frame_text = f"{self.frame_idx}/{total}" if total else str(self.frame_idx)

        head = [
            ("Stage", self.stage.key),
            ("Camera", getattr(self.source, "status", "-")),
            ("FPS", f"{fps:.1f}"),
            ("Latency", f"{proc_ms:.0f} ms"),
            ("Frame", frame_text),
            ("Size", f"{width}x{height}"),
        ]

        banner = "PAUSED" if self.paused else None
        if time.monotonic() < self.message_until:
            banner = self.message

        if self.show_panel:
            panel = render_panel(
                height, self.panel_width, self.stage.title,
                head + output.rows, self.stage.recent_events(), FOOTER, banner,
            )
            self.canvas = compose(image, panel)
        else:
            lines = [f"{self.stage.key}  FPS {fps:.1f}"] + ([banner] if banner else [])
            events = self.stage.recent_events()[:2]
            self.canvas = draw_mini_overlay(image, lines + events)

    def _show_no_signal(self) -> None:
        shape = self._last_shape or (480, 854, 3)
        blank = np.zeros(shape, np.uint8)
        cv2.putText(blank, "NO SIGNAL - reconnecting...", (30, shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
        self._render(StageOutput(blank, [("Camera", "LOST", BAD)]), shape, 0.0, 0.0)

    def _step(self) -> bool:
        """Читает и обрабатывает следующий кадр. False — завершить работу."""
        assert self.source is not None and self.stage is not None

        try:
            frame = self.source.read()
        except EOFError:
            if self.args.once:
                logger.info("Воспроизведение видео завершено")
                return False
            self._restart()
            return True

        if frame is None:  # нет сигнала: камера переподключается
            self._show_no_signal()
            return True

        frame = resize_to_width(frame, self.max_width)
        self._last_shape = frame.shape
        ts = (
            self.frame_idx / self.video_fps
            if self.source.is_file and self.video_fps > 0
            else time.monotonic()
        )

        started = time.perf_counter()
        output = self.stage.process(frame, ts)
        proc_ms = (time.perf_counter() - started) * 1000

        self.frame_idx += 1
        fps = self.fps_meter.tick()
        self._render(output, frame.shape, proc_ms, fps)
        return True

    # ---------- клавиши ----------

    def _handle_key(self, key: int) -> bool:
        """True — выйти."""
        if key in (ord("q"), 27):
            return True

        if key == ord(" "):
            self.paused = not self.paused
        elif key == ord("r"):
            self._restart()
        elif key == ord("x") and hasattr(self.source, "simulate_outage"):
            self.source.simulate_outage(5.0)  # безопасная имитация обрыва камеры
            self._notify("Simulated outage 5 s")
        elif key == ord("h"):
            self.show_panel = not self.show_panel
        elif key == ord("s") and self.canvas is not None and self.stage is not None:
            folder = Path("screenshots")
            folder.mkdir(exist_ok=True)
            path = folder / f"{self.stage.key}_{time.strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(str(path), self.canvas)
            self._notify(f"Saved {path.name}", 2.5)
        elif key in STAGE_KEYS:
            self.switch_stage(STAGE_KEYS[key])

        return False

    # ---------- главный цикл ----------

    def run(self) -> None:
        if not self.switch_stage(self.args.stage):
            raise SystemExit(f"Не удалось запустить этап '{self.args.stage}' (см. лог выше)")

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, self.max_width + self.panel_width, 640)

        try:
            while True:
                started = time.perf_counter()

                if not self.paused or self.canvas is None:
                    if not self._step():
                        break

                if self.canvas is not None:
                    cv2.imshow(WINDOW, self.canvas)

                if self.paused or self.frame_delay <= 0:
                    wait_ms = 30 if self.paused else 1
                else:
                    wait_ms = max(1, int((self.frame_delay - (time.perf_counter() - started)) * 1000))

                if self._handle_key(cv2.waitKey(wait_ms) & 0xFF):
                    break
        finally:
            if self.source is not None:
                self.source.close()
            cv2.destroyAllWindows()


def main(argv=None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    DemoApp(args, config).run()


if __name__ == "__main__":
    main()
