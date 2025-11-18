#!/usr/bin/env python3
"""export.py
Export a trained YOLO model to deployment formats (ONNX, OpenVINO, CoreML, TFLite, TensorRT engine, ...).

Why export?
    - Integrate with non-PyTorch runtimes (C++, Java, mobile, edge devices)
    - Optimize inference speed and memory via backends like TensorRT

Example usage:
    python yolo/export.py --weights runs/detect/yolo11s-checkpoint2/weights/best.pt --format onnx --imgsz 640 --dynamic
"""
from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export YOLO model (Ultralytics)")
    p.add_argument("--weights", type=Path, required=True, help="Path to trained weights .pt")
    p.add_argument("--format", type=str, default="onnx", help="Export format (onnx, openvino, coreml, tflite, engine, ...) ")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--dynamic", action="store_true", help="Enable dynamic axes for ONNX")
    return p.parse_args()


def main():
    args = parse_args()

    if not Path(args.weights).exists():
        raise FileNotFoundError(f"Weights not found at {args.weights}")

    from ultralytics import YOLO  # type: ignore

    model = YOLO(str(args.weights))  # load trained checkpoint
    # Export model. Some formats may require additional dependencies/drivers.
    model.export(format=args.format, imgsz=args.imgsz, dynamic=args.dynamic)
    print(f"Exported model to {args.format}. Check the weights directory.")


if __name__ == "__main__":
    main()
