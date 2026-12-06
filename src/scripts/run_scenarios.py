"""Прогон сценариев T-xx на видеофайлах без окна -> таблица протокола испытаний (шаблон Д).

    python -m src.scripts.run_scenarios
    python -m src.scripts.run_scenarios --only T-10 T-11 --out docs/test_protocol_auto.md

Сценарии описаны в configs/scenarios.yaml. Поддерживаются поля:
  video, expect, zero, max_per_track, max_latency_sec, max_frames, zones, type: outage|manual
События собираются в памяти (MemoryStorage), папка events/ не засоряется.
"""
from __future__ import annotations

import argparse
import operator
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

from config import DEFAULT_CONFIG_PATH, load_config
from src.capture.camera_monitor import CameraSupervisor
from src.capture.video_capture import VideoSource, resolve_source
from src.events.storage import MemoryStorage
from src.logging.setup import setup_logging
from src.pipeline.factory import PipelineBuilder

OPS = {">=": operator.ge, "<=": operator.le, "==": operator.eq, ">": operator.gt, "<": operator.lt}
_EXPECT = re.compile(r"\s*(>=|<=|==|>|<)\s*(\d+)\s*")


def parse_expect(value) -> tuple[str, int]:
    """'>=1' -> ('>=', 1); число 0 -> ('==', 0)."""
    if isinstance(value, int):
        return "==", value
    match = _EXPECT.fullmatch(str(value))
    if not match:
        raise ValueError(f"Не понимаю условие '{value}'. Примеры: '>=1', '==0', 0")
    return match.group(1), int(match.group(2))


def check_result(result: dict, scenario: dict) -> list[str]:
    """Возвращает список нарушенных условий (пустой список = PASS)."""
    failures: list[str] = []
    counts: Counter = result["counts"]
    expect = dict(scenario.get("expect") or {})

    for event_type in scenario.get("zero") or []:
        expect.setdefault(event_type, 0)

    for event_type, condition in expect.items():
        op, number = parse_expect(condition)
        actual = counts.get(event_type, 0)
        if not OPS[op](actual, number):
            failures.append(f"{event_type}: {actual} шт., ожидали {op}{number}")

    for event_type, limit in (scenario.get("max_per_track") or {}).items():
        worst = max(
            (n for (etype, tid), n in result["per_track"].items() if etype == event_type and tid is not None),
            default=0,
        )
        if worst > int(limit):
            failures.append(f"{event_type}: {worst} событий у одного трека, максимум {limit}")

    for event_type, limit in (scenario.get("max_latency_sec") or {}).items():
        first = result["first"].get(event_type)
        if first is None:
            failures.append(f"{event_type}: события нет, задержку проверить нельзя")
        elif first["latency_sec"] is not None and first["latency_sec"] > float(limit):
            failures.append(f"{event_type}: задержка {first['latency_sec']:.1f} с > {limit} с")

    return failures


def run_scenario(pipeline, storage, video_path: str, max_frames: int | None = None,
                 zones: dict | None = None) -> dict:
    """Гонит видео через конвейер. Время кадра = номер кадра / FPS файла."""
    storage.clear()
    pipeline.reset()

    saved_zones = pipeline.get_zones() if zones else None
    if zones:
        pipeline.set_zones(zones)

    video = VideoSource(resolve_source(video_path), reconnect_sec=0)
    video.open()
    fps = video.fps or 25.0

    index = 0
    first: dict[str, dict] = {}

    try:
        while max_frames is None or index < max_frames:
            try:
                frame = video.read()
            except EOFError:
                break

            before = len(storage.events)
            pipeline.process(frame, index / fps)

            for event in storage.events[before:]:
                first.setdefault(event["event_type"], {
                    "video_time_sec": round(index / fps, 2),
                    "latency_sec": (event.get("details") or {}).get("latency_sec"),
                })
            index += 1
    finally:
        video.close()
        if saved_zones is not None:
            pipeline.set_zones(saved_zones)   # вернуть боевую геометрию зон

    return _summary(storage, index, fps, first)


def run_outage(storage, video_path: str, cfg: dict) -> dict:
    """T-16/T-17: имитация потери камеры через CameraSupervisor (без нейросетей)."""
    storage.clear()
    video = VideoSource(resolve_source(video_path), reconnect_sec=0)
    video.open()
    camera = CameraSupervisor(
        video, camera_id="cam_test", storage=storage,
        reconnect_sec=float(cfg.get("reconnect_sec", 0.2)),
    )
    at_frame = int(cfg.get("at_frame", 20))
    total = int(cfg.get("total_frames", 80))
    duration = float(cfg.get("duration_sec", 2.0))
    got = 0

    try:
        while got < total:
            try:
                frame = camera.read()
            except EOFError:
                break
            if frame is None:
                continue
            got += 1
            if got == at_frame:
                camera.simulate_outage(duration)
    finally:
        camera.close()

    return _summary(storage, got, video.fps or 25.0, {})


def _summary(storage, frames: int, fps: float, first: dict) -> dict:
    return {
        "frames": frames,
        "fps": fps,
        "counts": Counter(e["event_type"] for e in storage.events),
        "per_track": Counter((e["event_type"], e.get("track_id")) for e in storage.events),
        "first": first,
    }


def format_row(scenario: dict, status: str, result: dict | None, notes: str) -> str:
    expect = dict(scenario.get("expect") or {})
    for event_type in scenario.get("zero") or []:
        expect.setdefault(event_type, 0)
    expected = ", ".join(f"{k} {v}" for k, v in expect.items()) or scenario.get("manual_expect", "-")

    if result is None:
        actual = scenario.get("manual_hint", "-")
    else:
        actual = ", ".join(f"{k}={v}" for k, v in sorted(result["counts"].items())) or "событий нет"
        for event_type, info in result["first"].items():
            if info["latency_sec"] is not None:
                actual += f"; {event_type}: на {info['video_time_sec']} с видео, задержка {info['latency_sec']:.1f} с"

    steps = scenario.get("steps") or f"run_scenarios, видео {scenario.get('video', '-')}"
    suffix = f" — {notes}" if notes else ""
    return (f"| {scenario['id']} | {scenario.get('title', '')} | {steps} | {expected} | "
            f"{actual} | {status}{suffix} |")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Прогон сценариев T-xx")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--scenarios", default="configs/scenarios.yaml")
    parser.add_argument("--only", nargs="*", help="только эти ID, например T-10 T-11")
    parser.add_argument("--out", default=None, help="сохранить таблицу в Markdown-файл")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    setup_logging(config, console=False)

    with open(args.scenarios, "r", encoding="utf-8") as file:
        scenarios = (yaml.safe_load(file) or {}).get("scenarios", [])

    if args.only:
        scenarios = [s for s in scenarios if s["id"] in args.only]

    storage = MemoryStorage()
    pipeline = None
    if any(s.get("type") not in ("manual", "outage") for s in scenarios):
        pipeline = PipelineBuilder(config, storage=storage).pipeline()

    rows = [
        "| ID | Условие | Шаги | Ожидаемый результат | Фактический результат | PASS/FAIL |",
        "|---|---|---|---|---|---|",
    ]
    failed = skipped = 0

    for scenario in scenarios:
        kind = scenario.get("type", "pipeline")

        if kind == "manual":
            rows.append(format_row(scenario, "РУЧНОЙ", None, ""))
            continue

        video = scenario.get("video", "")
        if not Path(video).is_file():
            rows.append(format_row(scenario, "SKIP", None, f"нет файла {video}"))
            skipped += 1
            print(f"{scenario['id']}: SKIP (нет файла {video})")
            continue

        if kind == "outage":
            result = run_outage(storage, video, scenario.get("outage") or {})
        else:
            result = run_scenario(pipeline, storage, video, scenario.get("max_frames"), scenario.get("zones"))

        failures = check_result(result, scenario)
        status = "PASS" if not failures else "FAIL"
        failed += bool(failures)
        rows.append(format_row(scenario, status, result, "; ".join(failures)))
        print(f"{scenario['id']}: {status} {'; '.join(failures)}")

    table = "\n".join(rows)
    print("\n" + table)
    print(f"\nFAIL: {failed}, SKIP: {skipped}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(table + "\n", encoding="utf-8")
        print(f"Таблица сохранена: {args.out}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

