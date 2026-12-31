import os
from pathlib import Path
import pytest
import numpy as np

@pytest.mark.parametrize("weights",["yolov8n.pt","yolo11n.pt"])
def test_real_model_blank_image(weights):
    if os.getenv("RUN_MODEL_TESTS")!="1":pytest.skip("Opt-in real model tests")
    from engine import Detector
    model=Detector(weights,imgsz=320)
    frame=np.zeros((320,320,3),dtype=np.uint8)
    out,objects,counts,ms=model.process(frame)
    assert out.shape==frame.shape and isinstance(objects,list) and isinstance(counts,dict) and ms>0
    out,objects,counts,ms=model.process(frame,track=True)
    assert out.shape==frame.shape and ms>0
