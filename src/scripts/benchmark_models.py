"""Сравнение форматов одной модели (.pt / .onnx / .engine) на одних и тех же кадрах.

    python -m scripts.benchmark_models --source datav/workers.mov \
        --models models/yolov8n.pt models/yolov8n.onnx --frames 100 --out docs/benchmark_models.md

Меряется только inference модели (без трекинга и событий): размер файла, среднее,
P95 и максимум latency, FPS, прирост RAM процесса.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import psutil

from config import DEFAULT_CONFIG_PATH, load_config
from src.capture.video_capture import VideoSource, resolve_source
from src.monitoring.benchmark import percentile
from src.pipeline.preprocess import resize_to_width


def load_frames(source: str, count: int, max_width: int) -> list:
    video = VideoSource(resolve_source(source), reconnect_sec=0)
    video.open()
    frames = []
    try:
        while len(frames) < count:
            try:
                frames.append(resize_to_width(video.read(), max_width))
            except EOFError:
                break
    finally:
        video.close()
    return frames


def bench_model(path: str, frames: list, imgsz: int, warmup: int, device: str | None) -> dict:
    from ultralytics import YOLO

    process = psutil.Process()
    rss_before = process.memory_info().rss

    model = YOLO(path, task="detect")
    kwargs = {"imgsz": imgsz, "conf": 0.25, "verbose": False}
    if device:
        kwargs["device"] = device

    for frame in frames[:warmup]:
        model.predict(frame, **kwargs)

    times_ms = []
    for frame in frames:
        t0 = time.perf_counter()
        model.predict(frame, **kwargs)
        times_ms.append((time.perf_counter() - t0) * 1000)

    avg = sum(times_ms) / len(times_ms)
    return {
        "name": Path(path).name,
        "format": Path(path).suffix.lstrip(".") or "?",
        "size_mb": Path(path).stat().st_size / 1024 / 1024,
        "avg": avg,
        "p95": percentile(times_ms, 95),
        "max": max(times_ms),
        "fps": 1000.0 / avg if avg > 0 else 0.0,
        "ram_delta_mb": (process.memory_info().rss - rss_before) / 1024 / 1024,
    }


def format_table(rows: list[dict]) -> str:
    lines = [
        "| Модель | Формат | Размер, МБ | Среднее, мс | P95, мс | Макс, мс | FPS (inference) | RAM +, МБ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['format']} | {r['size_mb']:.1f} | {r['avg']:.1f} | "
            f"{r['p95']:.1f} | {r['max']:.1f} | {r['fps']:.1f} | {r['ram_delta_mb']:.0f} |"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Сравнение форматов модели")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--source", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="cpu / 0 (первая GPU)")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    max_width = int(load_config(args.config).get("video", {}).get("max_width", 1000))
    frames = load_frames(args.source, args.frames, max_width)
    if not frames:
        print("Не удалось прочитать кадры из", args.source)
        return 1

    rows = []
    for path in args.models:
        print(f"Измеряю {path} ...")
        try:
            rows.append(bench_model(path, frames, args.imgsz, args.warmup, args.device))
        except Exception as exc:            # например, нет onnxruntime / TensorRT
            print(f"  пропущено: {type(exc).__name__}: {exc}")

    table = format_table(rows)
    print("\n" + table)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(table + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
