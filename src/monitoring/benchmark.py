from __future__ import annotations

import math
from collections import defaultdict, deque

# (ключ в timings_ms, подпись строки таблицы из методички 14.6)
TABLE_ROWS = [
    ("capture_ms", "Capture"),
    ("preprocess_ms", "Preprocessing"),
    ("inference_ms", "Inference"),
    ("ppe_ms", "PPE (crop inference)"),
    ("postprocess_ms", "Postprocessing"),
    ("event_ms", "Event processing"),
    ("total_ms", "Total pipeline"),
]


def percentile(values, q: float) -> float:
    """Перцентиль по методу ближайшего ранга (q = 0..100)."""
    data = sorted(values)
    if not data:
        return 0.0
    rank = max(1, math.ceil(q / 100.0 * len(data)))
    return float(data[min(rank, len(data)) - 1])


class LatencyStats:
    """Накопитель времени стадий: среднее, P95, максимум. window=None — хранить всё."""

    def __init__(self, window: int | None = 2000) -> None:
        self._data: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))

    def add(self, timings_ms: dict[str, float]) -> None:
        for key, value in timings_ms.items():
            self._data[key].append(float(value))

    def count(self, key: str = "total_ms") -> int:
        return len(self._data.get(key, ()))

    def summary(self) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for key, values in self._data.items():
            if not values:
                continue
            result[key] = {
                "avg": round(sum(values) / len(values), 2),
                "p95": round(percentile(values, 95), 2),
                "max": round(max(values), 2),
                "count": len(values),
            }
        return result

    def markdown_table(self) -> str:
        summary = self.summary()
        lines = [
            "| Компонент | Среднее, мс | P95, мс | Максимум, мс |",
            "|---|---|---|---|",
        ]
        for key, title in TABLE_ROWS:
            if key in summary:
                row = summary[key]
                lines.append(f"| {title} | {row['avg']:.2f} | {row['p95']:.2f} | {row['max']:.2f} |")
        return "\n".join(lines)
