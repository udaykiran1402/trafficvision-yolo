# Validation report

## Environment
- Python 3.12; Ultralytics 8.4.268; PyTorch 2.7.1 CPU; AMD EPYC 9V74.
- All 9 local tests passed: 7 unit tests and 2 real-weight inference/tracker initialization tests.
- Streamlit AppTest: Image and Video modes loaded without exceptions.
- Video smoke test: ten repeated frames decoded; YOLO11 + ByteTrack maintained two unique tracks (one car and one truck). No line crossings, as expected for a stationary repeated image. Counting unit tests cover both crossing directions, unique ID counting, hysteresis and reset.

## Custom dataset and training
- Ultralytics COCO128 original bounding boxes were filtered/remapped to five vehicle classes.
- 21 train images / 57 boxes; 8 validation images / 19 boxes. Seven background images total. No motorcycle in validation.
- Deterministic seed 42, no data duplication between this train and validation split.
- YOLO11n, 2 epochs, 256 px, batch size 1, 10 frozen backbone layers, CPU.

| Metric | Measured value |
|---|---:|
| Precision | 67.68% |
| Recall | 41.07% |
| mAP@0.50 | 47.15% |
| mAP@0.50:0.95 | 40.89% |
| Inference latency | 439.7 ms/image |
| Inference throughput | 2.27 FPS |

Evaluation: best.pt, validation split, batch size 1, 256 px. The dataset is very small and overlaps the pretrained COCO domain; these metrics demonstrate the working pipeline, **not production accuracy or an independent generalization estimate**. A three-epoch batch-4 attempt was killed under memory pressure, so the reduced configuration was used.

## Pretrained smoke benchmark
Same real COCO image (000000000247.jpg), CPU, 320 px, 10 timed runs after warm-up. These are end-to-end model-call timings, not the internal inference timer; CPU load varied during the test.

| Model | Mean latency | Approx. FPS | Detections at confidence 0.35 |
|---|---:|---:|---|
| YOLOv8 nano | 338.0 ms | 2.96 | None |
| YOLO11 nano | 185.1 ms | 5.40 | {'truck': 1, 'car': 1} |

YOLO11 returned stable IDs across five repeated-frame calls. YOLOv8 returned no detections at this confidence on that image; no comparative accuracy claim can be made from a single image. Live webcam hardware and real-world multi-camera video tracking have not been verified in the execution environment.

COCO labels were used for the initial trained model. The subsequent Roboflow experiment uses an existing labelled public dataset; no new human annotation session was performed.

## Reproduction
```bash
python dataset.py coco --source datasets/coco128 --output datasets/vehicles
python train.py --data datasets/vehicles/data.yaml --model yolo11n.pt --epochs 2 --imgsz 256 --batch 1 --freeze 10 --name vehicle-lowmem
python evaluate.py --data datasets/vehicles/data.yaml --model runs/detect/runs/train/vehicle-lowmem/weights/best.pt --imgsz 256
python benchmark.py --image datasets/vehicles/images/val/000000000247.jpg
```

## Pretrained validation (same eight labelled images)

Labels were mapped back to their original COCO IDs for pretrained evaluation. The table is for the four vehicle classes present in the labelled validation set. Model-call benchmark timings above are not directly comparable to the internal Ultralytics validation timer.

| Model | Precision | Recall | mAP50 | mAP50-95 | Inference ms | FPS |
|---|---:|---:|---:|---:|---:|---:|
| yolov8n.pt | 88.86% | 41.07% | 53.70% | 42.34% | 608.0 | 1.64 |
| yolo11n.pt | 65.65% | 48.10% | 52.71% | 43.20% | 1079.2 | 0.93 |

Use `python coco_eval_labels.py --source datasets/vehicles --output datasets/vehicles-coco-ids` then `python evaluate.py --data datasets/vehicles-coco-ids/data.yaml --model yolov8n.pt --imgsz 320` (repeat with yolo11n.pt). No independent generalization claim is made.

## Live deployment
The [Streamlit demo](https://trafficvision-udaykiran.streamlit.app/) loaded successfully, accepted a COCO image and returned two detections (car and truck), bounding boxes, class summary, and export controls. The deployed CPU cold model-call latency was 4211 ms at 640 px, so real-time speed on the free tier is not guaranteed.

Additional live checks:
- YOLO11, 320 px, 10-frame repeated-image video: 2 unique tracks, 0 crossings, 27.9 ms mean model-call latency (35.9 FPS equivalent). Repeated frames and small sample; not a real-world FPS guarantee.
- YOLOv8, 640 px, confidence 0.25, official Ultralytics bus example: 1 bus, 85.6 ms model-call latency (11.7 FPS equivalent).
- WebRTC and camera snapshot controls loaded successfully; a physical webcam stream was not tested.

## Roboflow Traffic-Vehicle v2 — custom YOLO11 experiment

The [source dataset](https://universe.roboflow.com/krissz/traffic-vehicle-7lcvb/dataset/2) (Krissz, CC BY 4.0) contains 1,896 original images. The CPU experiment uses 591 images and 2,653 boxes: 320 train (1,446 boxes), 96 validation (494 boxes), and all 175 source test images (713 boxes). Exact image hashes do not overlap between the three splits. Source annotation quality and repeated camera scenes remain limitations.

YOLO11n transfer learning: 2 epochs, 320 px, batch 4, 10 frozen layers, CPU. Validation mAP50 increased from 27.85% to 34.42%. The selected best checkpoint was then evaluated on the reserved source test split.

| Metric | Test result |
|---|---:|
| Precision | 34.69% |
| Recall | 41.39% |
| mAP@0.50 | 36.61% |
| mAP@0.50:0.95 | 23.89% |
| Inference latency | 222.67 ms/image |
| Inference throughput | 4.49 FPS |

| Class | Test instances | mAP50 (rounded) |
|---|---:|---:|
| Bicycle | 78 | 14.6% |
| Car | 314 | 64.1% |
| Motorcycle | 156 | 27.2% |
| Bus | 112 | 47.7% |
| Truck | 53 | 29.4% |

This short CPU run is a reproducible demonstration, not a production-quality detector. More epochs, GPU training, scene-grouped splits and annotation review are recommended. This is bounding-box detection, not separate image-level classification. FPS uses the internal inference timer (not full pipeline throughput). No comparison against pretrained models on this test set has been made.

Artifacts: [test metrics](roboflow_evaluation.json), [training history](roboflow_training_results.csv), [dataset manifest](roboflow_manifest.json), [reproduction](ROBOFLOW.md).
