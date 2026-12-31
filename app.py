"""TrafficVision | Browser dashboard for YOLO vehicle analytics."""
import csv
import io
import json
import os
import tempfile
from pathlib import Path
from statistics import mean
import cv2
import numpy as np
import streamlit as st
from engine import Detector, MODELS
import threading

st.set_page_config(page_title="TrafficVision | Vehicle Analytics", page_icon="🚦",layout="wide")
st.title("TrafficVision")
st.caption("Vehicle detection · Multi-object tracking · Traffic analytics")
st.sidebar.header("Detection settings")
available_models=dict(MODELS)
custom=os.environ.get("TRAFFICVISION_CUSTOM_WEIGHTS") or ("roboflow-yolo11n.pt" if Path("roboflow-yolo11n.pt").is_file() else None)
if custom and Path(custom).is_file() and Path(custom).suffix==".pt":
    available_models["Custom trained YOLO11 (traffic)"]=custom
weights=available_models[st.sidebar.selectbox("Model",list(available_models),index=1)]
confidence = st.sidebar.slider("Confidence threshold",.1,.9,.35,.05)
size = st.sidebar.select_slider("Inference resolution",options=[320,416,640],value=640)
line = st.sidebar.slider("Counting line position",.15,.85,.55,.05)
import torch
device = st.sidebar.selectbox("Device",["cpu","0"] if torch.cuda.is_available() else ["cpu"])
mode=st.radio("Input source",["Image","Video","Live webcam"],horizontal=True)
def make_detector():
    return Detector(weights,confidence,size,device,line)
def decode(data):
    image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Cannot decode this image.")
    return image
def show_stats(area, counts, latency, unique=None, crossing=None):
    cols=area.columns(4)
    cols[0].metric("Vehicles in frame",sum(counts.values()))
    cols[1].metric("Inference latency",f"{latency:.1f} ms")
    cols[2].metric("Inference throughput",f"{1000/max(latency,.01):.1f} FPS")
    cols[3].metric("Unique tracks" if unique is not None else "Vehicle classes",unique if unique is not None else len(counts))
    if crossing is not None:
        area.caption(f"Directional line crossings: {crossing}")
def csv_bytes(rows,fields):
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()
def image_panel(data):
    det=make_detector()
    rendered,objects,counts,latency=det.process(decode(data))
    show_stats(st,counts,latency)
    a,b=st.columns([3,1])
    a.image(rendered,channels="BGR",use_container_width=True)
    b.subheader("Vehicle breakdown")
    b.dataframe([{"class":k,"count":v} for k,v in sorted(counts.items())],hide_index=True,use_container_width=True)
    rows=[{"class":d["label"],"confidence":round(d["confidence"],4),
           "x1":round(d["box"][0]),"y1":round(d["box"][1]),"x2":round(d["box"][2]),"y2":round(d["box"][3])} for d in objects]
    st.download_button("Export detections CSV",csv_bytes(rows,["class","confidence","x1","y1","x2","y2"]),"detections.csv","text/csv")
    st.download_button("Download annotated image",cv2.imencode(".jpg",rendered)[1].tobytes(),"detections.jpg","image/jpeg")
try:
    if mode=="Image":
        upload=st.file_uploader("Upload traffic image",type=["jpg","jpeg","png","webp"])
        if upload:
            with st.spinner("Running vehicle detection..."):
                image_panel(upload.getvalue())
        else:
            st.info("Upload a road or parking image to detect cars, buses, trucks, motorcycles and bicycles.")
    elif mode=="Video":
        upload=st.file_uploader("Upload traffic video",type=["mp4","avi","mov","mkv"])
        limit=st.slider("Maximum frames to process",30,1500,300,30)
        st.caption("Video runs use ByteTrack IDs and count each track once. Each track can contribute at most one directional crossing.")
        if upload and st.button("Analyze video",type="primary"):
            with tempfile.TemporaryDirectory() as td:
                inp=Path(td)/("input"+Path(upload.name).suffix)
                inp.write_bytes(upload.getvalue())
                cap=cv2.VideoCapture(str(inp))
                if not cap.isOpened():
                    raise ValueError("Cannot open this video.")
                det=make_detector()
                preview=st.empty()
                stats=st.container()
                progress=st.progress(0)
                latency=[]; counts={}; n=0
                try:
                    while n<limit:
                        ok,frame=cap.read()
                        if not ok: break
                        annotated,_,counts,ms=det.process(frame,track=True)
                        n+=1; latency.append(ms)
                        if n%5==0 or n==1:
                            preview.image(annotated,channels="BGR",use_container_width=True)
                            progress.progress(min(n/limit,1))
                finally:
                    cap.release()
                if not n:
                    raise ValueError("No decodable video frames.")
                preview.image(annotated,channels="BGR",use_container_width=True)
                progress.progress(1.)
                show_stats(stats,counts,mean(latency),sum(det.counter.unique.values()),sum(det.counter.crossings.values()))
                st.success(f"Processed {n} frames. FPS is inference-only, not playback FPS.")
                rows=det.counter.rows()
                st.dataframe(rows,hide_index=True,use_container_width=True)
                st.download_button("Export traffic counts CSV",csv_bytes(rows,["class","unique tracks","crossed down","crossed up"]),"traffic_counts.csv","text/csv")
    else:
        st.caption("Grant browser camera permissions. Live mode uses WebRTC; restrictive networks may need a TURN relay. A camera snapshot works as fallback.")
        from streamlit_webrtc import webrtc_streamer
        import av
        session_lock=threading.Lock()
        detector=[None]
        def callback(frame):
            with session_lock:
                if detector[0] is None:
                    detector[0]=make_detector()
                annotated,_,counts,ms=detector[0].process(frame.to_ndarray(format="bgr24"),track=True)
                text=f"Frame: {sum(counts.values())} | Unique: {sum(detector[0].counter.unique.values())} | Crossings: {sum(detector[0].counter.crossings.values())} | {1000/max(ms,.01):.1f} FPS"
                cv2.putText(annotated,text,(10,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),2)
                return av.VideoFrame.from_ndarray(annotated,format="bgr24")
        webrtc_streamer(key=f"traffic-{weights}-{confidence}-{size}-{line}-{device}",video_frame_callback=callback,
                       media_stream_constraints={"video":True,"audio":False},
                       rtc_configuration={"iceServers":[{"urls":["stun:stun.l.google.com:19302"]}]},
                       async_processing=False)
        with st.expander("Camera snapshot fallback"):
            shot=st.camera_input("Take photo")
            if shot: image_panel(shot.getvalue())
except Exception as e:
    st.error(f"Unable to process input: {e}")
evaluation=Path(__file__).with_name("roboflow_evaluation.json")
if evaluation.exists():
    try:
        report=json.loads(evaluation.read_text())
        with st.expander("Custom YOLO11 validation metrics"):
            st.caption("Roboflow Traffic-Vehicle v2 • held-out test split • CPU experiment")
            cols=st.columns(4)
            for col,key,label in zip(cols,["precision","recall","mAP50","mAP50_95"],["Precision","Recall","mAP50","mAP50–95"]):
                col.metric(label,f"{report[key]:.1%}")
            st.caption("Experimental results on a source-defined test split; repeated camera views and annotation noise can limit generalization.")
    except (OSError,ValueError,KeyError):
        st.warning("Evaluation report unavailable.")
st.divider()
st.caption("Counts are estimates. Track fragmentation, occlusion, camera angle and lighting can affect results. The app does not persist uploaded media to permanent storage.")
