#!/usr/bin/env python3
"""predict.py
Run inference with a trained YOLO model on images/videos/URLs.

What this script does:
        - Loads a model checkpoint (default: latest runs/detect/*/weights/best.pt if not provided)
        - Runs prediction on a path/URL/glob/video directory
        - Optionally saves annotated media and YOLO-format label txt files

Examples:
        python yolo/predict.py --source ../test/images
        python yolo/predict.py --weights runs/detect/train/weights/best.pt --source some_video.mp4 --save --save_txt
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, List


ROOT = Path(__file__).resolve().parents[1]


def latest_best_weights(runs_dir: Path) -> Optional[Path]:
    """Return the most recently modified `runs/detect/*/weights/best.pt` if it exists.

    This is a convenience so you can omit --weights after training.
    """
    detect_dir = runs_dir / "detect"
    if not detect_dir.exists():
        return None
    # Find subdirs that contain weights/best.pt, pick the newest by mtime
    candidates: List[Path] = []
    for sub in sorted(detect_dir.glob("*/weights/best.pt")):
        candidates.append(sub)
    if not candidates:
        return None
    # Sort by modification time
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="YOLO prediction (Ultralytics)")
    p.add_argument("--weights", type=Path, default=None, help="Path to trained weights .pt; defaults to latest runs/detect/*/weights/best.pt")
    p.add_argument("--source", type=str, default=str(ROOT / "test" / "images"), help="Image/video/dir/URL for inference")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--iou", type=float, default=0.45, help="IoU threshold")
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--save", action="store_true", help="Save annotated images/videos")
    p.add_argument("--save_txt", action="store_true", help="Save results as YOLO txt labels")
    p.add_argument("--save_conf", action="store_true", help="Save confidences in txt labels")
    p.add_argument("--save_crop", action="store_true", help="Save cropped detections")
    p.add_argument("--name", type=str, default="predict", help="Run name inside runs/detect/")
    return p.parse_args()


def main():
    args = parse_args()

    # Resolve default weights if not provided
    weights = args.weights
    if weights is None:
        # Try to find the latest trained weights if user didn't provide any
        weights = latest_best_weights(ROOT / "runs")
        if weights is None:
            raise FileNotFoundError(
                "No weights provided and none found under runs/. Pass --weights (e.g., 'yolo11n.pt' or a local best.pt)."
            )

    from ultralytics import YOLO  # type: ignore  # heavy import at runtime only

    model = YOLO(str(weights))

    # Build kwargs for model.predict; leaving unset params out keeps console logs readable.
    predict_kwargs = dict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=args.save,
        save_txt=args.save_txt,
        save_conf=args.save_conf,
        save_crop=args.save_crop,
        name=args.name,
    )

    # Note: For long videos, consider stream=True to avoid RAM build-up.
    results = model.predict(**predict_kwargs)
    print("Inference complete. See runs/detect/* for annotated outputs.")


if __name__ == "__main__":
    main()
