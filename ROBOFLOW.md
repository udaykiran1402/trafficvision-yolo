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
The script filters and remaps the original COCO class IDs, preserves human-provided vehicle boxes, includes some negative/background images, and uses a deterministic split. Labels consist of class ID and normalized x center, y center, width, height. COCO128 is extremely small and overlaps the pretraining domain. Do not interpret its metrics as generalization or production accuracy. Refer to COCO source image licenses before redistributing images. No dataset images are committed.
