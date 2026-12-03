"""Benchmark полного конвейера на видеофайле: FPS, latency (avg/P95/max), ресурсы.

    python -m scripts.benchmark --source datav/workers.mov --frames 300 --warmup 20 --out docs/benchmark.md

Запускайте и на ПК, и на Edge-устройстве, и для разных моделей/форматов:
результаты каждого запуска сохраняйте отдельным файлом (--out) и сравнивайте в отчёте.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from config import DEFAULT_CONFIG_PATH, load_config
from src.capture.video_capture import VideoSource, resolve_source
from src.events.storage import MemoryStorage
from src.logging.setup import setup_logging
from src.monitoring.benchmark import LatencyStats
from src.monitoring.system import SystemMonitor
from src.pipeline.factory import PipelineBuilder


def run_benchmark(pipeline, video_path: str, frames: int = 300, warmup: int = 20,
                  monitor: SystemMonitor | None = None) -> dict:
    """Гонит frames кадров (после warmup прогревочных) и собирает статистику по стадиям."""
    video = VideoSource(resolve_source(video_path), reconnect_sec=0)
    video.open()
    fps_video = video.fps or 25.0

    stats = LatencyStats(window=None)
    samples: list[dict] = []
    index = 0
    measured = 0
    wall_start = None

    try:
        while measured < frames:
            t0 = time.perf_counter()
            try:
                frame = video.read()
            except EOFError:                      # короткое видео — идём по кругу
                video.restart()
                pipeline.reset()
                index = 0
                continue
            capture_ms = (time.perf_counter() - t0) * 1000

            result = pipeline.process(frame, index / fps_video)
            index += 1

            if index <= warmup and measured == 0 and wall_start is None:
                continue                          # прогрев: загрузка весов, JIT, кэши

            if wall_start is None:
                wall_start = t0

            timings = dict(result.timings_ms)
            timings["capture_ms"] = capture_ms
            timings["total_ms"] += capture_ms
            stats.add(timings)
            measured += 1

            if monitor is not None and measured % 25 == 0:
                samples.append(monitor.snapshot())
    finally:
        video.close()

    elapsed = time.perf_counter() - wall_start if wall_start is not None else 0.0
    return {
        "frames": measured,
        "fps": measured / elapsed if elapsed > 0 else 0.0,
        "stats": stats,
        "samples": samples,
    }


def format_report(result: dict, title: str) -> str:
    stats: LatencyStats = result["stats"]
    lines = [
        f"## {title}",
        "",
        f"Кадров измерено: {result['frames']}",
        f"End-to-end FPS: {result['fps']:.2f}",
        "",
        stats.markdown_table(),
        "",
    ]

    samples = result["samples"]
    if samples:
        def peak(key):
            values = [s[key] for s in samples if s.get(key) is not None]
            return max(values) if values else None

        lines += [
            "Ресурсы под нагрузкой (максимум за прогон):",
            f"- CPU: {peak('cpu_percent')} %",
            f"- RAM системы: {peak('ram_percent')} %, процесс: {peak('process_rss_mb')} МБ",
            f"- Температура: {peak('temperature_c')} °C (None — датчик недоступен)",
            f"- GPU: {samples[-1].get('gpu')}",
            f"- Свободно на диске: {samples[-1]['disk_free_gb']} ГБ",
        ]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark конвейера")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--source", required=True, help="видеофайл для прогона")
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--title", default="Benchmark конвейера")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    setup_logging(config, console=False)

    pipeline = PipelineBuilder(config, storage=MemoryStorage()).pipeline()
    result = run_benchmark(pipeline, args.source, args.frames, args.warmup, SystemMonitor("."))
    report = format_report(result, args.title)
    print(report)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report + "\n", encoding="utf-8")
        print(f"\nСохранено: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
