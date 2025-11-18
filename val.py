#!/usr/bin/env python3
"""val.py
Validate a trained YOLO model on the validation split defined in `data.yaml`.

What happens:
    - Loads weights (.pt)
    - Runs model.val(...) to compute metrics (precision, recall, mAP, losses)
    - Writes results under runs/detect/<name>/

Typical usage:
    python yolo/val.py --weights runs/detect/yolo11s-checkpoint2/weights/best.pt --data data.yaml --imgsz 640 --device 0

Presentation tip: Use this script output (results.csv, confusion matrix) to discuss generalization vs training set.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]


def default_data_yaml() -> Path:
    return ROOT / "data.yaml"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Validate YOLO model (Ultralytics)")
    p.add_argument("--weights", type=Path, required=True, help="Path to trained weights .pt")
    p.add_argument("--data", type=Path, default=default_data_yaml(), help="Path to data.yaml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--name", type=str, default="val")
    return p.parse_args()


def main():
    args = parse_args()

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found at {data_yaml}")
    if not Path(args.weights).exists():
        raise FileNotFoundError(f"Weights not found at {args.weights}")

    from ultralytics import YOLO  # type: ignore

    model = YOLO(str(args.weights))  # Load trained checkpoint

    # Ultralytics val() handles dataloader creation and metrics computation.
    results = model.val(data=str(data_yaml), imgsz=args.imgsz, device=args.device, name=args.name)
    print("Validation complete. See runs/detect/* for metrics.")


if __name__ == "__main__":
    main()
