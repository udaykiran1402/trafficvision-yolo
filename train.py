"""Fine-tune YOLOv8 or YOLO11 using a YOLO detection dataset."""
import argparse
from ultralytics import YOLO

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--model",default="yolo11n.pt")
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--imgsz",type=int,default=640)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--device",default="cpu")
    p.add_argument("--workers",type=int,default=0)
    p.add_argument("--name",default="vehicle-training")
    p.add_argument("--freeze",type=int,default=0,help="Freeze backbone layers for low-resource experiments")
    a=p.parse_args()
    YOLO(a.model).train(data=a.data,epochs=a.epochs,imgsz=a.imgsz,batch=a.batch,
                       device=a.device,workers=a.workers,project="runs/train",name=a.name,
                       seed=42,deterministic=True,plots=True,freeze=a.freeze,amp=a.device!="cpu")
