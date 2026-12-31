"""Local webcam/video CLI with real-time ByteTrack and counting."""
import argparse
import cv2
from engine import Detector

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",default="0");p.add_argument("--model",default="yolo11n.pt")
    p.add_argument("--device",default="cpu");p.add_argument("--imgsz",type=int,default=640)
    p.add_argument("--conf",type=float,default=.35);p.add_argument("--headless",action="store_true")
    p.add_argument("--max-frames",type=int,default=0)
    a=p.parse_args()
    cap=cv2.VideoCapture(int(a.source) if a.source.isdecimal() else a.source)
    if not cap.isOpened(): raise SystemExit("Source cannot be opened")
    det=Detector(a.model,a.conf,a.imgsz,a.device)
    lat=[]; count=0
    try:
        while not a.max_frames or count<a.max_frames:
            ok,frame=cap.read()
            if not ok:break
            rendered,_,counts,ms=det.process(frame,track=True)
            count+=1;lat.append(ms)
            if not a.headless:
                cv2.imshow("TrafficVision - q to quit",rendered)
                if cv2.waitKey(1)&255==ord("q"):break
    finally:
        cap.release()
        if not a.headless:cv2.destroyAllWindows()
    print({"frames":count,"unique_tracks":dict(det.counter.unique),"crossings":det.counter.rows(),
           "mean_latency_ms":sum(lat)/len(lat) if lat else None})
