"""Ground-truth detection evaluation; writes actual metrics as JSON."""
import argparse
import json
from pathlib import Path
import platform
import torch
from ultralytics import YOLO

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--model",required=True)
    p.add_argument("--imgsz",type=int,default=640)
    p.add_argument("--batch",type=int,default=1)
    p.add_argument("--device",default="cpu")
    p.add_argument("--split",choices=["val","test"],default="val")
    p.add_argument("--output",default="artifacts/evaluation.json")
    a=p.parse_args()
    result=YOLO(a.model).val(data=a.data,imgsz=a.imgsz,batch=a.batch,device=a.device,
                             split=a.split,workers=0,plots=True,project="runs/eval")
    ms=float(result.speed["inference"])
    out=dict(model=str(a.model),data=a.data,split=a.split,image_size=a.imgsz,batch_size=a.batch,device=a.device,
             precision=float(result.box.mp),recall=float(result.box.mr),mAP50=float(result.box.map50),
             mAP50_95=float(result.box.map),inference_ms=ms,inference_fps=1000/ms if ms else None,
             preprocess_ms=float(result.speed["preprocess"]),postprocess_ms=float(result.speed["postprocess"]),
             torch=torch.__version__,platform=platform.platform())
    path=Path(a.output);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
