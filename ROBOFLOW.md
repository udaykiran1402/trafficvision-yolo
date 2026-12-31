# Custom dataset and annotation workflow

## Roboflow
1. Create an **object detection** project in Roboflow with car, bus, truck, motorcycle and bicycle classes.
2. Upload images you own or have permission to use. Do not upload private surveillance, number-plate or face imagery without appropriate consent.
3. Use the bounding-box annotation tool to tightly label each visible vehicle, including partially occluded objects where identifiable. Confirm every label; check for missing boxes, duplicate labels and class disagreements.
4. Create a dataset version with train/validation/test splits (suggested 70/20/10). Group adjacent video frames into a single split to prevent leakage.
5. Export in YOLOv8 format; YOLO11 consumes the same normalized bounding-box layout. Download locally or use the script with environment variables:
```bash
pip install roboflow
export ROBOFLOW_API_KEY=YOUR_PRIVATE_KEY
python dataset.py roboflow --workspace YOUR_WORKSPACE --project YOUR_PROJECT --version 1 --output datasets/roboflow
python train.py --data datasets/roboflow/data.yaml --model yolo11n.pt --device 0 --epochs 40
```
Keep the key in local secrets, never commit it to GitHub. Roboflow export requires a valid project and API access. The repository contains the integration; the initial training experiment uses existing COCO annotations rather than claiming new human labels on Roboflow.

## Reproduce the initial dataset
Download the Ultralytics COCO128 archive:
```bash
curl -L -o coco128.zip https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip
unzip coco128.zip -d datasets
python dataset.py coco --source datasets/coco128 --output datasets/vehicles
python dataset.py validate --root datasets/vehicles
```
The script filters and remaps the original COCO class IDs, preserves human-provided vehicle boxes, includes some negative/background images, and uses a deterministic split. Labels consist of class ID and normalized x center, y center, width, height. COCO128 is extremely small and overlaps the pretraining domain. Do not interpret its metrics as generalization or production accuracy. Refer to COCO source image licenses before redistributing images. No full dataset is committed.

## Verified Roboflow Universe experiment

Dataset: [Traffic-Vehicle v2](https://universe.roboflow.com/krissz/traffic-vehicle-7lcvb/dataset/2), by Krissz, Roboflow Universe; CC BY 4.0. The supplied dataset ZIP contained 1,896 images (1,349 train, 372 valid, 175 test) with six classes.

We preserve the source split and remap Bicycle, Bus, Car, Motorcycle and Truck to canonical five vehicle classes. We exclude Traffic-light, convert polygon annotations to enclosing bounding boxes, and reject malformed labels. Exact image byte duplicates are removed, giving priority to the test split and then validation. The process checks normalized YOLO coordinates; near-duplicate scenes are not automatically checked.

The CPU experiment selects 320 training images and 96 validation images (with extra representation of rarer classes); all 175 test images are retained. See `roboflow_manifest.json` for measured counts. The full dataset is not redistributed in the code repository; only small attributed evaluation examples are included in assets/. The pretrained checkpoint is the official YOLO11n model.

```bash
python prepare_roboflow.py --archive Traffic-Vehicle.v2i.yolov8.zip --output datasets/roboflow-vehicles --train-limit 320 --val-limit 96
python train.py --data datasets/roboflow-vehicles/data.yaml --model yolo11n.pt --epochs 2 --imgsz 320 --batch 4 --freeze 10 --name roboflow-vehicles-v2
# Use actual trained best.pt path printed by the trainer:
python evaluate.py --data datasets/roboflow-vehicles/data.yaml --model runs/detect/runs/train/roboflow-vehicles-v2/weights/best.pt --imgsz 320 --batch 4 --split test --output roboflow_evaluation.json
```
To use all non-duplicate source images, pass `--train-limit 0 --val-limit 0` and use a fresh output directory. A GPU is recommended for longer experiments.
