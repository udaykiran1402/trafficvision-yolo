# TrafficVision | YOLO Vehicle Analytics

An end-to-end computer vision project for vehicle detection, classification, counting, and multi-object tracking. It supports pretrained **YOLOv8** and **YOLO11**, with a configurable training pipeline, a Streamlit dashboard, and reproducible evaluation.

**Live demo:** [trafficvision-udaykiran.streamlit.app](https://trafficvision-udaykiran.streamlit.app/)

## Features

- Identify five vehicle classes: car, truck, bus, motorcycle, bicycle.
- Analyze images, uploaded videos, live browser webcam (WebRTC), or a local camera.
- ByteTrack assigns persistent track IDs; report occupancy, unique tracks and one directional line crossing per track.
- Adjustable confidence, inference resolution, and counting-line location.
- CSV exports, annotated still-image downloads, inference latency and FPS.
- Custom YOLO-format dataset preparation, bounding-box validation, Roboflow export integration, training, evaluation, and benchmark scripts.

## Architecture

```mermaid
flowchart LR
  A[Image / video / webcam] --> B[OpenCV frame decoding]
  B --> C[YOLOv8 / YOLO11]
  C --> D[Vehicle class and bounding box]
  D --> E[ByteTrack]
  E --> F[Unique count and line crossing]
  D --> G[Streamlit dashboard]
  F --> G
  G --> H[CSV metrics]
```

## Run locally (CPU)

Python 3.11 or 3.12 recommended. This project uses official Ultralytics weights (automatically downloaded on first inference).
```bash
git clone https://github.com/udaykiran1402/trafficvision-yolo.git
cd trafficvision-yolo
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

For local camera access:
```bash
python monitor.py --source 0 --model yolo11n.pt
python monitor.py --source traffic.mp4 --model yolov8n.pt
```
Press q to exit. Webcam streaming in remote deployments uses WebRTC, which requires browser camera permission and sometimes a TURN relay; use image capture or local mode if unavailable.

For administrators, set `TRAFFICVISION_CUSTOM_WEIGHTS` to a **trusted** trained checkpoint on the server to expose custom inference. Users cannot upload arbitrary model files. Do not load untrusted PyTorch checkpoints.

## Training and evaluation

The Roboflow Traffic-Vehicle v2 experiment uses 591 images and 2,653 annotated vehicle boxes across five classes (320 training, 96 validation, 175 test images). See [dataset and annotation guide](ROBOFLOW.md) for preprocessing, source attribution and reproducibility. GPU users should install the appropriate CUDA build of PyTorch/torchvision instead of the pinned CPU wheels.

```bash
python prepare_roboflow.py --archive Traffic-Vehicle.v2i.yolov8.zip --output datasets/roboflow-vehicles --train-limit 320 --val-limit 96
python train.py --data datasets/roboflow-vehicles/data.yaml --model yolo11n.pt --epochs 2 --imgsz 320 --batch 4 --freeze 10 --name roboflow-vehicles-v2
# Use the actual best.pt path printed by the trainer:
python evaluate.py --data datasets/roboflow-vehicles/data.yaml --model runs/detect/runs/train/roboflow-vehicles-v2/weights/best.pt --imgsz 320 --batch 4 --split test --output roboflow_evaluation.json
python benchmark.py --image path/to/traffic.jpg
```
Precision, recall and mAP require ground-truth labels. Inference FPS is 1000 / measured inference milliseconds; excludes video capture and display. Track IDs are not physical vehicle identities, and occlusion can fragment tracks. Evaluation results are limited to the specific dataset, checkpoint, image size and hardware.

## Test
```bash
pip install pytest
python -m pytest -q
# Downloads/loads real weights for both detectors; verifies tracker can initialize.
RUN_MODEL_TESTS=1 python -m pytest -q
```
Check [validation report](VALIDATION.md) for the experimental results and limitations. The two-epoch Roboflow YOLO11n experiment measured **36.61% mAP50**, **34.69% precision**, **41.39% recall**, and **222.67 ms/image (4.49 inference FPS)** on the 175-image source test split at 320 px, CPU, batch 4. These are preliminary results; longer training and annotation review are needed.

## Deploy on Streamlit Community Cloud

Select this repository, branch `main`, entry point `app.py`; use Python 3.12 if supported. The CPU requirements and system packages are included. Pretrained inference is deployed and verified. The included custom Roboflow checkpoint is automatically selectable in the dashboard. The first inference may be slow while fetching weights. No API credentials are needed for pretrained inference.

## Responsible use

Aggregate vehicle analytics only; the project does not identify drivers or read license plates. Run on footage you have rights to process. This is an educational prototype, not safety-critical traffic control. Ultralytics is distributed under AGPL-3.0 or commercial licensing; review its licensing before commercial deployment. COCO source image licenses vary.
