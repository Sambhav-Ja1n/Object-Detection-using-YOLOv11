#!/usr/bin/env python3
"""stream.py
Real-time webcam or RTSP/HTTP stream inference using a trained YOLO model.

Features:
    - Live frame capture (local webcam index or RTSP/HTTP URL)
    - Batched single-frame inference (kept simple for latency)
    - Overlays bounding boxes, class labels, confidences
    - Optional video recording of annotated output
    - Graceful exit (Ctrl+C or window close)

Usage examples:
    # Local webcam (index 0)
    python yolo/stream.py --weights model_best.pt --source 0 --imgsz 640 --conf 0.4

    # RTSP camera
    python yolo/stream.py --weights model_best.pt --source rtsp://user:pass@ip:554/stream1 --imgsz 640 --conf 0.35

    # Save annotated output
    python yolo/stream.py --weights model_best.pt --source 0 --record out.mp4 --imgsz 640

Performance tips:
    - Lower --imgsz to improve FPS.
    - Reduce window rendering by disabling display (--no-display) for pure headless processing.
    - For multiple cameras, consider a thread/process per source.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import cv2  # OpenCV for video capture & drawing
from ultralytics import YOLO  # type: ignore


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-time YOLO stream inference")
    p.add_argument("--weights", type=Path, required=True, help="Path to trained weights .pt")
    p.add_argument("--source", type=str, default="0", help="Webcam index (int) or video/RTSP/HTTP path/URL")
    p.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--iou", type=float, default=0.45, help="IoU threshold for NMS")
    p.add_argument("--device", type=str, default=None, help="Device id (e.g. '0' for GPU, or 'cpu')")
    p.add_argument("--record", type=str, default=None, help="Optional output video file to save annotated stream")
    p.add_argument("--no-display", action="store_true", help="Disable GUI window display (headless mode)")
    p.add_argument("--hide-conf", action="store_true", help="Hide confidence scores in labels")
    p.add_argument("--fps", type=int, default=0, help="Target processing FPS (0 = as fast as possible)")
    return p.parse_args()


def open_source(src: str) -> cv2.VideoCapture:
    """Open the video source. If src is an integer-like string, treat as webcam index."""
    if src.isdigit():
        cap = cv2.VideoCapture(int(src))
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {src}")
    return cap


def init_writer(record_path: str, cap: cv2.VideoCapture) -> Optional[cv2.VideoWriter]:
    """Initialize a video writer if recording is requested."""
    if not record_path:
        return None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0  # fallback if FPS not reported
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return cv2.VideoWriter(record_path, fourcc, fps, (width, height))


def draw_detections(frame, results, hide_conf: bool = False):
    """Overlay YOLO detections on the frame.

    results: Ultralytics Results object list (we expect length 1 for single frame)
    """
    if not results:
        return frame
    res = results[0]
    if not hasattr(res, "boxes"):
        return frame
    boxes = res.boxes
    names = res.names  # class index -> label mapping
    for box in boxes:
        cls_id = int(box.cls[0]) if box.cls is not None else -1
        conf = float(box.conf[0]) if box.conf is not None else 0.0
        xyxy = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
        x1, y1, x2, y2 = map(int, xyxy)
        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
        text = label if hide_conf else f"{label} {conf:.2f}"
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, text, (x1, max(y1 - 6, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return frame


def main():
    args = parse_args()

    if not args.weights.exists():
        raise FileNotFoundError(f"Weights not found: {args.weights}")

    model = YOLO(str(args.weights))

    cap = open_source(args.source)
    writer = init_writer(args.record, cap)

    last_time = time.time()
    frame_interval = 0.0
    if args.fps > 0:
        frame_interval = 1.0 / args.fps

    print("Starting real-time inference. Press Ctrl+C or close window to exit.")
    try:
        while True:
            grabbed, frame = cap.read()
            if not grabbed:
                print("Stream ended or failed.")
                break

            # Optional FPS throttling
            if frame_interval > 0:
                now = time.time()
                wait = (last_time + frame_interval) - now
                if wait > 0:
                    time.sleep(wait)
                last_time = time.time()

            # Inference (single frame). For lower latency, avoid accumulating results in RAM.
            results = model.predict(frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device, verbose=False)
            annotated = draw_detections(frame, results, hide_conf=args.hide_conf)

            if writer:
                writer.write(annotated)

            if not args.no_display:
                cv2.imshow("YOLO Stream", annotated)
                # Exit on ESC or q
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    print("Exit requested by user.")
                    break
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        cap.release()
        if writer:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        print("Clean shutdown.")


if __name__ == "__main__":
    main()
