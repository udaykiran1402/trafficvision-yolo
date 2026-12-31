"""Compare both pretrained detectors on the same image with warm-up and ByteTrack smoke."""
import argparse
import json
from pathlib import Path
from statistics import mean,median
import cv2
import torch
from engine import Detector,MODELS

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--image",required=True);p.add_argument("--imgsz",type=int,default=320)
    p.add_argument("--iterations",type=int,default=10);p.add_argument("--output",default="artifacts/benchmark.json")
    a=p.parse_args()
    frame=cv2.imread(a.image)
    if frame is None: raise SystemExit("Unreadable input image")
    report=[]
    for title,weight in MODELS.items():
        det=Detector(weight,imgsz=a.imgsz)
        det.process(frame)
        vals=[]
        for _ in range(a.iterations):
            annotated,objects,counts,ms=det.process(frame)
            vals.append(ms)
        # A repeated-frame smoke test confirms tracker initialization and stable IDs, not realistic tracking accuracy.
        ids=[]
        for _ in range(5):
            _, tracked, _,_=det.process(frame,track=True)
            ids.append(sorted(d["id"] for d in tracked if d["id"] is not None))
        report.append(dict(model=title,weights=weight,device="cpu",imgsz=a.imgsz,iterations=a.iterations,
                           source=Path(a.image).name,counts=counts,mean_ms=mean(vals),median_ms=median(vals),
                           fps=1000/mean(vals),track_ids_by_frame=ids,unique_tracks=dict(det.counter.unique),
                           torch=torch.__version__))
    out=Path(a.output);out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
