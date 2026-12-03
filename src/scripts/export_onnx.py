"""Экспорт модели в ONNX (и, при наличии NVIDIA GPU + TensorRT, в engine).

    python -m scripts.export_onnx --model models/yolov8n.pt
    python -m scripts.export_onnx --model models/yolov8n.pt --format engine --half     # TensorRT FP16
    python -m scripts.export_onnx --model models/yolov8n.pt --format engine --int8 --data configs/dataset1.yaml

Для ONNX нужны пакеты onnx и onnxruntime:  pip install onnx onnxruntime
(на машине с NVIDIA GPU вместо onnxruntime — onnxruntime-gpu).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Экспорт модели для Edge AI")
    parser.add_argument("--model", required=True)
    parser.add_argument("--format", choices=["onnx", "engine"], default="onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--half", action="store_true", help="FP16 (для engine на GPU)")
    parser.add_argument("--int8", action="store_true", help="INT8 (нужна калибровка: --data)")
    parser.add_argument("--data", default=None, help="dataset.yaml для калибровки INT8")
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    kwargs = {"format": args.format, "imgsz": args.imgsz}
    if args.half:
        kwargs["half"] = True
    if args.int8:
        kwargs["int8"] = True
        if args.data:
            kwargs["data"] = args.data

    out = YOLO(args.model).export(**kwargs)
    size = Path(out).stat().st_size / 1024 / 1024
    print(f"Готово: {out}  ({size:.1f} МБ)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
