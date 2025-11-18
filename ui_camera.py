#!/usr/bin/env python3
"""ui_camera.py
Minimal Tkinter UI to run real-time YOLO inference from a webcam index or RTSP/HTTP URL.

Features:
  - Source entry: camera index (e.g., 0) or URL
  - Start/Stop buttons
  - Confidence slider
  - Optional recording to runs/detect/stream-ui-*.mp4
  - Live annotated preview embedded in the window

Notes:
  - Uses GPU automatically if available; otherwise falls back to CPU.
  - Requires Pillow for rendering frames in Tkinter (added to requirements.txt).
"""
from __future__ import annotations

import sys
import threading
import time
import queue
from pathlib import Path
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO  # type: ignore

try:
    import torch  # type: ignore
except Exception:  # pragma: no cover - torch should exist with ultralytics, but guard anyway
    torch = None

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
except Exception as e:
    print("Tkinter is required for the UI.")
    raise

try:
    from PIL import Image, ImageTk  # type: ignore
except Exception as e:
    print("Pillow is required for the UI. Please install it: pip install pillow")
    raise


# ---------- Utility helpers ----------

def project_root() -> Path:
    # yolo/ui_camera.py -> parent is yolo/, parent.parent is project root
    return Path(__file__).resolve().parent.parent


def find_weights() -> Path:
    """Return a reasonable default weights path.
    Tries in order: model_best.pt, yolo11s.pt, yolo11n.pt at project root.
    """
    root = project_root()
    for name in ("model_best.pt", "yolo11s.pt", "yolo11n.pt"):
        p = root / name
        if p.exists():
            return p
    # Fallback: return a model name string path; Ultralytics will download if needed
    return Path("yolov8n.pt")  # harmless fallback; unlikely used here


def parse_source(text: str):
    text = text.strip()
    if text.isdigit():
        return int(text)
    return text


def draw_detections(frame: np.ndarray, results, hide_conf: bool = False) -> np.ndarray:
    if not results:
        return frame
    res = results[0]
    if not hasattr(res, "boxes"):
        return frame
    boxes = res.boxes
    names = res.names
    for box in boxes:
        cls_id = int(box.cls[0]) if box.cls is not None else -1
        conf = float(box.conf[0]) if box.conf is not None else 0.0
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
        text = label if hide_conf else f"{label} {conf:.2f}"
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, text, (x1, max(y1 - 6, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return frame


class CameraApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("YOLO Camera")
        self.geometry("960x700")
        self.resizable(True, True)

        self.model: Optional[YOLO] = None
        self.device = "0" if (torch and torch.cuda.is_available()) else "cpu"

        # UI State
        self.var_source = tk.StringVar(value="0")
        self.var_conf = tk.DoubleVar(value=0.35)
        self.var_record = tk.BooleanVar(value=False)
        self.var_status = tk.StringVar(value="Idle")
        self.var_weights = tk.StringVar(value=str(find_weights()))

        # Worker state
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._writer: Optional[cv2.VideoWriter] = None
        self._frame_queue: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=1)

        self._build_ui()
        self.after(30, self._update_preview_loop)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ---------- UI construction ----------
    def _build_ui(self):
        pad = {"padx": 8, "pady": 6}

        top = ttk.Frame(self)
        top.pack(fill=tk.X, **pad)

        ttk.Label(top, text="Source (index or URL):").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.var_source, width=28).pack(side=tk.LEFT, **pad)

        ttk.Label(top, text="Confidence:").pack(side=tk.LEFT)
        ttk.Scale(top, from_=0.05, to=0.9, variable=self.var_conf, orient=tk.HORIZONTAL, length=140).pack(side=tk.LEFT, **pad)
        ttk.Label(top, textvariable=self.var_conf, width=5).pack(side=tk.LEFT)

        ttk.Checkbutton(top, text="Record", variable=self.var_record).pack(side=tk.LEFT, **pad)

        ttk.Button(top, text="Start", command=self.start).pack(side=tk.LEFT, **pad)
        ttk.Button(top, text="Stop", command=self.stop).pack(side=tk.LEFT, **pad)

        # Weights row
        wrow = ttk.Frame(self)
        wrow.pack(fill=tk.X, **pad)
        ttk.Label(wrow, text="Weights:").pack(side=tk.LEFT)
        ttk.Entry(wrow, textvariable=self.var_weights, width=60).pack(side=tk.LEFT, fill=tk.X, expand=True, **pad)

        # Status
        status_row = ttk.Frame(self)
        status_row.pack(fill=tk.X, **pad)
        ttk.Label(status_row, textvariable=self.var_status, anchor="w").pack(side=tk.LEFT)

        # Preview area
        self.preview = ttk.Label(self)
        self.preview.pack(fill=tk.BOTH, expand=True, **pad)

    # ---------- Worker lifecycle ----------
    def start(self):
        if self._worker and self._worker.is_alive():
            messagebox.showinfo("Running", "Stream already running.")
            return
        try:
            weights_path = Path(self.var_weights.get()).expanduser()
            if not weights_path.exists():
                messagebox.showerror("Weights not found", f"Could not find weights: {weights_path}")
                return
            self.model = YOLO(str(weights_path))
        except Exception as e:
            messagebox.showerror("Model error", f"Failed to load model: {e}")
            return

        source = parse_source(self.var_source.get())
        self._cap = cv2.VideoCapture(source)
        if not self._cap.isOpened():
            messagebox.showerror("Source error", f"Could not open source: {self.var_source.get()}")
            self._cap.release()
            self._cap = None
            return

        # Prepare recorder if requested
        self._writer = None
        if self.var_record.get():
            runs_dir = project_root() / "runs" / "detect"
            runs_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d-%H%M%S")
            out_path = runs_dir / f"stream-ui-{ts}.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            fps = self._cap.get(cv2.CAP_PROP_FPS) or 25.0
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self._writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
            self.var_status.set(f"Recording to {out_path}")
        else:
            self.var_status.set("Running…")

        self._stop_event.clear()
        self._worker = threading.Thread(target=self._run_loop, daemon=True)
        self._worker.start()

    def stop(self):
        self.var_status.set("Stopping…")
        self._stop_event.set()
        if self._worker and self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self._release_io()
        self.var_status.set("Stopped")

    def _on_close(self):
        self.stop()
        self.destroy()

    # ---------- Inference & preview ----------
    def _run_loop(self):
        assert self.model is not None
        assert self._cap is not None
        device = self.device
        imgsz = 640
        conf = float(self.var_conf.get())
        iou = 0.45
        writer = self._writer

        last_t = time.time()
        try:
            while not self._stop_event.is_set():
                ok, frame = self._cap.read()
                if not ok:
                    self.var_status.set("Stream ended.")
                    break

                results = self.model.predict(
                    frame,
                    imgsz=imgsz,
                    conf=conf,
                    iou=iou,
                    device=device,
                    verbose=False,
                )
                annotated = draw_detections(frame, results)

                if writer is not None:
                    writer.write(annotated)

                # Send latest frame to UI (drop older if queue is full)
                try:
                    if self._frame_queue.full():
                        _ = self._frame_queue.get_nowait()
                    self._frame_queue.put_nowait(annotated.copy())
                except queue.Full:
                    pass

                # light FPS status
                now = time.time()
                dt = now - last_t
                if dt >= 1.0:
                    self.var_status.set(f"Running… {int(1.0 / max(1e-3, dt))} FPS")
                    last_t = now
        except Exception as e:
            self.var_status.set(f"Error: {e}")
        finally:
            self._release_io()

    def _release_io(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
            self._writer = None

    def _update_preview_loop(self):
        try:
            frame = self._frame_queue.get_nowait()
            # Convert BGR -> RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            im = Image.fromarray(rgb)
            # Resize to fit current window (maintain aspect ratio)
            max_w = max(320, self.preview.winfo_width() or 960)
            max_h = max(240, self.preview.winfo_height() or 540)
            im.thumbnail((max_w, max_h))
            imgtk = ImageTk.PhotoImage(image=im)
            # Keep reference to avoid GC
            self.preview.imgtk = imgtk
            self.preview.configure(image=imgtk)
        except queue.Empty:
            pass
        finally:
            self.after(15, self._update_preview_loop)


def main():
    app = CameraApp()
    app.mainloop()


if __name__ == "__main__":
    main()
