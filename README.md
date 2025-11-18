<img width="789" height="1033" alt="image" src="https://github.com/user-attachments/assets/98c3bc15-9428-4448-90f6-ea0246a01707" />
<div align="center">

# Object Detection: Animal / Car / Person (YOLOv11)

High-performance, production-oriented object detection pipeline (training, evaluation, inference, export, real-time streaming UI) for three critical CCTV surveillance classes: **Animal**, **Car**, **Person**.

</div>

## 1. Overview
This repository delivers a deployable detection stack built on **Ultralytics YOLO** (v11 family). It includes:
- Reproducible fine-tuning on a curated Roboflow dataset (YOLO format)
- Automated metric extraction (mAP50 / mAP50-95, Precision, Recall)
- Batch and real-time inference (script + GUI)
- Model export workflows (ONNX, etc.) for downstream integration
- Clean modular Python entrypoints under `yolo/` for clear responsibility separation

Current benchmark (YOLO11s fine-tuned):
| Metric | Best Epoch (70) | Final Epoch (80) |
| ------ | --------------- | ---------------- |
| mAP50  | 0.4760          | 0.4657           |
| mAP50-95 | 0.2707        | 0.262x (approx)  |
| Precision | 0.5735       | 0.5609           |
| Recall | 0.4706          | 0.4655           |

> These values come from `runs/detect/yolo11s-checkpoint2/results.csv` processed via `yolo/analyze_results.py`.

## 2. Directory Structure (Slim Distribution)
```
repo/
	README.md
	requirements.txt
	yolo/                  # Core pipeline scripts (train / val / predict / export / stream / ui)
	tools/                 # Utility helpers (label counting, etc.)
```
Excluded from version control to keep the repository lean:
```
train/   valid/   test/   runs/   *.pt   *.onnx   *.engine   *.tflite
```
You must provide your own dataset and weights (see Setup).

## 3. Environment Setup (Windows / PowerShell)
```powershell
python -m venv .venv
".venv\Scripts\Activate"; pip install --upgrade pip
pip install -r requirements.txt
```
GPU acceleration (NVIDIA): install the matching PyTorch CUDA wheel if not automatically resolved.

## 4. Dataset Acquisition
Export or collect a YOLO-format dataset with three classes: Animal, Car, Person.

Place it at a chosen DATA_ROOT (e.g., `D:/datasets/acp`) with subfolders:
```
<DATA_ROOT>/train/images
<DATA_ROOT>/train/labels
<DATA_ROOT>/valid/images
<DATA_ROOT>/valid/labels
<DATA_ROOT>/test/images
<DATA_ROOT>/test/labels
```
Create your own data.yaml (or pass `--data` to scripts). Minimal example:
```yaml
train: D:/datasets/acp/train/images
val: D:/datasets/acp/valid/images
test: D:/datasets/acp/test/images
nc: 3
names: ['Animal', 'Car', 'Person']
```

Optionally set an environment variable and reference it in custom scripts:
```
$env:ACP_DATA="D:/datasets/acp"
```

## 5. Training
```powershell
python yolo\train.py --model yolo11s.pt --epochs 80 --batch 16 --imgsz 640 --name acp-pro
```
Key notes:
- `--data` defaults to `data.yaml`.
- Adjust `--imgsz` or `--batch` if GPU memory is constrained.
- For experimentation switch to `yolo11n.pt` (faster) or scale up beyond `yolo11s.pt` once stable.

## 6. Validation
```powershell
python yolo\val.py --weights runs\detect\acp-pro\weights\best.pt
```
Generates metrics JSON/CSV and plots under the run directory.

## 7. Inference (Batch)
Images or videos:
```powershell
# Auto-select latest best weights if --weights omitted
python yolo\predict.py --source test\images --imgsz 640 --conf 0.25

# Explicit weights + video source
python yolo\predict.py --weights model_best.pt --source .\sample.mp4 --save --save_txt --save_conf
```
Outputs: annotated media + label .txt files under `runs/detect/<name>/`.

## 8. Real-Time Streaming (Headless)
```powershell
python yolo\stream.py --weights model_best.pt --source 0 --imgsz 640 --conf 0.35
```
Options:
- `--source 0` for default webcam; supply RTSP/HTTP URL for network cameras.
- `--record out.mp4` to save annotated video.
- `--no-display` for pure processing mode.

## 9. Desktop Camera UI
Launch minimal GUI (Tkinter + Pillow):
```powershell
python yolo\ui_camera.py
```
Features: source selector, confidence slider, optional recording, live annotated preview. Produces recordings under `runs/detect/stream-ui-*.mp4`.

## 10. Metrics & Analysis
```powershell
python yolo\analyze_results.py --results runs\detect\yolo11s-checkpoint2\results.csv --output runs\detect\yolo11s-checkpoint2\plots
```
Generates `training_analysis.png` (loss curves + P/R + mAP) and prints best vs final epoch summary.

## 11. Export for Deployment
```powershell
python yolo\export.py --weights model_best.pt --format onnx
```
Supported: onnx, openvino, coreml, tflite, engine (TensorRT) etc. Integrate ONNX with C++/Rust/Go stacks or accelerate with TensorRT.

## 12. Operational Guidance
Performance considerations:
- Lower `--imgsz` for higher FPS in constrained environments.
- Use `yolo11n.pt` for edge hardware; switch to `yolo11s.pt` or larger for accuracy.
- Batch inference for large offline video archives; streaming for live CCTV.

Data quality:
- Maintain balanced samples across classes; periodic label audit recommended.
- Consider augmenting with low-light / motion blur scenes to improve nighttime robustness.

## 13. Roadmap
- [ ] Per-class mAP dashboard aggregation
- [ ] Lightweight REST API wrapper (FastAPI) for remote ingest
- [ ] Automatic RTSP reconnect logic in `stream.py`
- [ ] On-device quantization pipeline (INT8 TensorRT)

## 14. Security & Compliance
- All model weights are locally stored; no external calls at inference time beyond optional Ultralytics initial downloads.
- Verify legal compliance when monitoring public spaces; anonymization layers (e.g., face blurring) can be added upstream.

## 15. Maintenance
Run periodic dependency updates:
```powershell
pip install --upgrade -r requirements.txt
```
Pin exact versions in production (freeze with `pip freeze > lock.txt`) for deterministic deployments.

## 16. Attribution
Built on Ultralytics YOLO. Dataset originally exported via Roboflow. Internal customization, training procedure, and deployment scripts authored for a production surveillance context.

---
For issues or operational inquiries: open a GitHub Issue in this repository.

