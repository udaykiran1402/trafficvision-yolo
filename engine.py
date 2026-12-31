from collections import Counter
from time import perf_counter
import cv2
import numpy as np
from counting import TrafficCounter

VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle"}
MODELS = {"YOLOv8 nano": "yolov8n.pt", "YOLO11 nano": "yolo11n.pt"}
COLORS = {"car": (225,183,48), "truck": (40,175,255), "bus": (196,105,255),
          "motorcycle": (68,210,122), "bicycle": (255,150,100)}

class Detector:
    def __init__(self, weights, confidence=.35, imgsz=640, device="cpu", line_ratio=.55):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.confidence, self.imgsz, self.device = confidence, imgsz, device
        self.counter = TrafficCounter(line_ratio)
        self.classes = [int(k) for k, v in self.model.names.items() if v.lower() in VEHICLES]
        if not self.classes:
            raise ValueError("Model must contain vehicle class names: " + ", ".join(sorted(VEHICLES)))

    def process(self, frame, track=False):
        opts = dict(conf=self.confidence, imgsz=self.imgsz, device=self.device,
                    classes=self.classes, verbose=False)
        t0 = perf_counter()
        result = (self.model.track(frame, persist=True, tracker="bytetrack.yaml", **opts)
                  if track else self.model.predict(frame, **opts))[0]
        latency = (perf_counter() - t0) * 1000
        objects = []
        if result.boxes is not None:
            boxes = result.boxes
            ids = boxes.id.cpu().tolist() if boxes.id is not None else [None]*len(boxes)
            for box, cls, conf, tid in zip(boxes.xyxy.cpu().tolist(), boxes.cls.cpu().tolist(),
                                           boxes.conf.cpu().tolist(), ids):
                objects.append(dict(box=box, label=result.names[int(cls)].lower(),
                                    confidence=conf, id=int(tid) if tid is not None else None))
        counts = self.counter.update(objects, frame.shape[0]) if track else Counter(d["label"] for d in objects)
        rendered = frame.copy()
        if track:
            y = int(frame.shape[0]*self.counter.line_ratio)
            cv2.line(rendered, (0,y), (frame.shape[1]-1,y), (255,255,255), 2)
            cv2.putText(rendered, "Counting line", (8,max(20,y-8)), cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
        for d in objects:
            x1,y1,x2,y2 = map(int,d["box"])
            color = COLORS.get(d["label"],(100,200,100))
            caption = f'{d["label"]} {d["confidence"]:.0%}' + (f' #{d["id"]}' if d["id"] is not None else "")
            cv2.rectangle(rendered,(x1,y1),(x2,y2),color,2)
            (w,h),_ = cv2.getTextSize(caption,cv2.FONT_HERSHEY_SIMPLEX,.52,1)
            top=max(0,y1-h-8)
            cv2.rectangle(rendered,(x1,top),(x1+w+8,top+h+8),color,-1)
            cv2.putText(rendered,caption,(x1+4,top+h+3),cv2.FONT_HERSHEY_SIMPLEX,.52,(15,15,15),1)
        return rendered, objects, dict(counts), latency
