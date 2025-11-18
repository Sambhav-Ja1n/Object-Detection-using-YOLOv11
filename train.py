#!/usr/bin/env python3
"""train.py
High-level training entrypoint for fine-tuning a YOLO model (Ultralytics) on this Roboflow-exported dataset.

Key responsibilities:
1. Parse command-line arguments (model choice, imgsz, epochs, etc.).
2. Locate and validate `data.yaml` (defines class names and dataset split paths).
3. Load a pretrained YOLO checkpoint (transfer learning for faster convergence).
4. Call `model.train(...)` with only the non-None parameters for a clean, minimal API usage.
5. Print a pointer to where best weights and logs are stored.

Common usage examples (from project root):
    python yolo/train.py --model yolo11s.pt --epochs 80 --imgsz 640 --device 0 --cache disk --name yolo11s-run
    python yolo/train.py --model runs/detect/yolo11s-run/weights/best.pt --epochs 40 --imgsz 960 --device 0 --name yolo11s-hires

Argument notes:
    --save-period N   : save a checkpoint every N epochs (1 = every epoch, -1 = disabled)
    --patience P      : early stopping patience based on validation improvements
    --cache [ram|disk]: speed up dataloading at cost of RAM or disk usage
    --cos-lr          : enable cosine LR schedule (smooth decay)
    --lr0             : override default initial learning rate if needed

Outputs:
    runs/detect/<name>/weights/best.pt  : best model by validation metric
    runs/detect/<name>/results.csv      : per-epoch metrics and losses
    runs/detect/<name>/plots/*          : confusion matrix, curves (if plots enabled by Ultralytics defaults)

Presentation tip: emphasize that this script is intentionally lean—logic for hyperparameter sweeps or progressive resizing
can live in separate experiment scripts without cluttering the core training interface.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional


def default_data_yaml() -> Path:
    # data.yaml is in the dataset root: parent of this file's folder
    return Path(__file__).resolve().parents[1] / "data.yaml"


def parse_args() -> argparse.Namespace:
    """Build and return the CLI argument parser for training.

    We keep defaults conservative so the script works out-of-the-box on mid-range GPUs.
    """
    p = argparse.ArgumentParser(description="Train YOLO on the Roboflow dataset (Ultralytics)")
    p.add_argument("--model", type=str, default="yolo11n.pt", help="Ultralytics model checkpoint to start from")
    p.add_argument("--data", type=Path, default=default_data_yaml(), help="Path to data.yaml")
    p.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    p.add_argument("--imgsz", type=int, default=640, help="Image size")
    p.add_argument("--batch", type=int, default=16, help="Batch size")
    p.add_argument("--device", type=str, default=None, help="Device id, e.g. '0' for GPU0, 'cpu' for CPU")
    p.add_argument("--workers", type=int, default=8, help="Dataloader workers")
    p.add_argument("--name", type=str, default="train", help="Run name inside runs/detect/")
    p.add_argument("--patience", type=int, default=50, help="Early stopping patience")
    p.add_argument("--cache", type=str, default=None, choices=["ram", "disk"], help="Cache images for faster training")
    p.add_argument("--cos-lr", action="store_true", help="Use cosine learning rate schedule")
    p.add_argument("--save-period", type=int, default=-1, help="Save checkpoint every N epochs (-1 disables)")
    p.add_argument("--lr0", type=float, default=None, help="Initial learning rate (optional)")
    p.add_argument("--project", type=Path, default=None, help="Project directory under runs/ (optional)")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    return p.parse_args()


def train():
    """Main training routine.

    Steps:
        1. Parse CLI args.
        2. Validate presence of data.yaml.
        3. Lazy-import Ultralytics YOLO module (keeps import overhead out of syntax checks).
        4. Instantiate model from a pretrained weight (transfer learning base).
        5. Build a kwargs dict excluding None values for clarity.
        6. Launch training; Ultralytics handles scheduler, early stopping, plotting.
        7. Print pointer to best weights.
    """
    args = parse_args()

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml not found at: {data_yaml}. Adjust --data path.")

    # Heavy import deferred: avoids requiring ultralytics during static analysis.
    from ultralytics import YOLO  # type: ignore

    model = YOLO(args.model)  # loads pretrained weights (.pt) or a previous best checkpoint

    # Build kwargs dynamically to avoid passing None values; keeps console log tidy.
    train_kwargs = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "name": args.name,
        "patience": args.patience,
        "seed": args.seed,
    }
    if args.project is not None:
        train_kwargs["project"] = str(args.project)
    if args.lr0 is not None:
        train_kwargs["lr0"] = args.lr0
    if args.cache is not None:
        train_kwargs["cache"] = args.cache
    if args.cos_lr:
        train_kwargs["cos_lr"] = True
    if args.save_period is not None and args.save_period >= 0:
        train_kwargs["save_period"] = args.save_period

    results = model.train(**train_kwargs)  # returns training metrics dict

    # Attempt to locate best checkpoint path (Ultralytics attribute may vary by version).
    weights = None
    try:
        weights = model.ckpt_path if hasattr(model, "ckpt_path") else None
    except Exception:
        pass
    print("Training finished.")
    if weights:
        print(f"Best weights likely saved near: {weights}")
    print("Check the runs/ directory for logs, metrics, and weights.")


if __name__ == "__main__":
    train()
