"""Precision / Recall / F1 при заданных порогах confidence + mAP на test-выборке.

    python -m scripts.eval_thresholds --model models/best0611firedoobuch.pt \
        --data configs/dataset2.yaml --split test --thresholds 0.30 0.50 0.70

Почему не model.val(conf=...) три раза: в Ultralytics метрики P/R/F1 из val() берутся
в точке максимума F1 по кривой, поэтому при conf=0.3/0.5/0.7 числа почти не отличаются.
Здесь val() запускается один раз с очень низким conf, а P/R читаются из кривых
«метрика — confidence» именно в точках ваших порогов (IoU = 0.5).
"""
from __future__ import annotations

import argparse
import sys

import numpy as np


def f1_score(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="P/R/F1 по порогам confidence")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.30, 0.50, 0.70])
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    model = YOLO(args.model)
    metrics = model.val(
        data=args.data, split=args.split, imgsz=args.imgsz,
        conf=0.001, iou=0.6, plots=False, verbose=False,
    )
    box = metrics.box

    px = getattr(box, "px", None)
    p_curve = getattr(box, "p_curve", None)
    r_curve = getattr(box, "r_curve", None)
    if px is None or p_curve is None or r_curve is None or len(np.asarray(p_curve)) == 0:
        print("Эта версия ultralytics не отдаёт кривые P/R (pip install -U ultralytics).")
        return 1

    px, p_curve, r_curve = np.asarray(px), np.asarray(p_curve), np.asarray(r_curve)
    class_ids = list(getattr(box, "ap_class_index", range(len(p_curve))))
    names = model.names

    print(f"\nМодель: {args.model}   выборка: {args.split}   IoU=0.5")
    print(f"mAP@0.5 = {box.map50:.3f}    mAP@0.5:0.95 = {box.map:.3f}\n")
    print("| Порог | Класс | Precision | Recall | F1 |")
    print("|---|---|---|---|---|")

    for thr in args.thresholds:
        idx = int(np.argmin(np.abs(px - thr)))
        ps, rs = [], []
        for row, class_id in enumerate(class_ids):
            p, r = float(p_curve[row, idx]), float(r_curve[row, idx])
            ps.append(p), rs.append(r)
            print(f"| {thr:.2f} | {names[int(class_id)]} | {p:.3f} | {r:.3f} | {f1_score(p, r):.3f} |")
        mp, mr = float(np.mean(ps)), float(np.mean(rs))
        print(f"| {thr:.2f} | **все (среднее)** | {mp:.3f} | {mr:.3f} | {f1_score(mp, mr):.3f} |")

    return 0


if __name__ == "__main__":
    sys.exit(main())