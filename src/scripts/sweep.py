"""Подбор порога правила (spill / smoke / fire) на наборе роликов -> таблица «порог x ролик».

    python -m src.scripts.sweep --rule spill --values 0.5 0.6 0.7 0.8 \
        --videos datav/spill2.mp4 datav/workers.mov datav/water3.mov --max-frames 400 --out docs/sweep_spill.md

    # сравнение цветового фильтра огня: два запуска, с --color-ratio и без
    python -m src.scripts.sweep --rule fire --values 0.45 --videos datav/fire_only.mp4 datav/headlights.mp4 --out docs/sweep_fire_off.md
    python -m src.scripts.sweep --rule fire --values 0.45 --videos datav/fire_only.mp4 datav/headlights.mp4 --color-ratio 0.12 --out docs/sweep_fire_on.md

Ячейка = число событий данного типа на ролике. Хорошо: на «целевых» роликах >=1, на «негативных» 0.
Значения ниже порога детектора (models.<модель>.confidence) реально не действуют - скрипт предупредит.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import DEFAULT_CONFIG_PATH, load_config
from src.analytics.fire_filters import make_fire_color_filter
from src.events.storage import MemoryStorage
from src.logging.setup import setup_logging
from src.pipeline.factory import PipelineBuilder
from src.scripts.run_scenarios import run_scenario

RULES = {
    "spill": ("spill_confidence", "spill_detected"),
    "smoke": ("smoke_confidence", "smoke_detected"),
    "fire": ("fire_confidence", "fire_detected"),
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Подбор порога правила")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--rule", required=True, choices=list(RULES))
    parser.add_argument("--values", nargs="+", type=float, required=True)
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--color-ratio", type=float, default=None, help="включить цветовой фильтр огня")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    setup_logging(config, console=False)

    storage = MemoryStorage()
    pipeline = PipelineBuilder(config, storage=storage).pipeline()
    api_key, event_type = RULES[args.rule]

    if args.color_ratio is not None and args.rule == "fire":
        pipeline.detection_engine.filters["fire"] = make_fire_color_filter(args.color_ratio)
    elif args.rule == "fire":
        pipeline.detection_engine.filters.pop("fire", None)

    names = [Path(v).name for v in args.videos]
    lines = [
        f"Правило: {args.rule}, событие {event_type}, цветовой фильтр: "
        f"{args.color_ratio if args.color_ratio is not None else 'выкл'}",
        "",
        "| Порог | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]

    for value in args.values:
        outcome = pipeline.apply_thresholds({api_key: value})
        for warning in outcome["warnings"]:
            print("ВНИМАНИЕ:", warning)

        cells = []
        for video in args.videos:
            if not Path(video).is_file():
                cells.append("нет файла")
                continue
            result = run_scenario(pipeline, storage, video, args.max_frames)
            cells.append(str(result["counts"].get(event_type, 0)))
            print(f"порог {value}: {Path(video).name} -> {cells[-1]}")

        lines.append(f"| {value:.2f} | " + " | ".join(cells) + " |")

    table = "\n".join(lines)
    print("\n" + table)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(table + "\n", encoding="utf-8")
        print(f"Сохранено: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())