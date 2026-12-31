"""Prepare a vehicle-only dataset from YOLO-labelled COCO images or a Roboflow export."""
import argparse
import os
import random
import shutil
from pathlib import Path
from collections import Counter
import yaml

CLASSES = ["bicycle","car","motorcycle","bus","truck"]
COCO = {1:0,2:1,3:2,5:3,7:4}
EXTS={".jpg",".jpeg",".png",".webp"}

def validate(root):
    root=Path(root)
    config=yaml.safe_load((root/"data.yaml").read_text())
    names=config["names"]
    nc=len(names)
    stats={}
    for split in ("train","val","test"):
        path=root/"images"/split
        if not path.is_dir(): continue
        labels=root/"labels"/split
        images=sorted(p for p in path.iterdir() if p.suffix.lower() in EXTS)
        counts=Counter()
        for image in images:
            label=labels/(image.stem+".txt")
            if not label.exists(): raise ValueError(f"Missing label: {image}")
            for ln in label.read_text().splitlines():
                vals=ln.split()
                if not vals: continue
                if len(vals)!=5: raise ValueError(f"Malformed row: {label}")
                c=int(vals[0]); x,y,w,h=map(float,vals[1:])
                if not 0<=c<nc or not all(0<=z<=1 for z in [x,y,w,h]) or min(w,h)<=0:
                    raise ValueError(f"Invalid YOLO box: {label}")
                counts[c]+=1
        if not images: raise ValueError(f"No images in {path}")
        stats[split]={"images":len(images),"boxes":sum(counts.values()),"classes":dict(counts)}
    if not {"train","val"}<=stats.keys(): raise ValueError("Missing train/val splits")
    return stats

def prepare_coco(source, output, seed=42):
    source,output=Path(source),Path(output)
    if output.exists() and any(output.iterdir()): raise ValueError("Output must be empty")
    pairs=[]
    for image in sorted((source/"images"/"train2017").glob("*")):
        if image.suffix.lower() not in EXTS: continue
        p=source/"labels"/"train2017"/(image.stem+".txt")
        rows=[]
        if p.exists():
            for ln in p.read_text().splitlines():
                vals=ln.split()
                if vals and int(vals[0]) in COCO:
                    rows.append(" ".join([str(COCO[int(vals[0])]),*vals[1:]]))
        pairs.append((image,rows))
    positive=[p for p in pairs if p[1]]
    negative=[p for p in pairs if not p[1]]
    rng=random.Random(seed)
    rng.shuffle(positive); rng.shuffle(negative)
    selected=positive + negative[:max(4,len(positive)//3)]
    # Split positives and negatives separately so both partitions contain positives.
    splits={"train":[],"val":[]}
    for group in (positive,negative[:max(4,len(positive)//3)]):
        cut=max(1,round(len(group)*.75))
        splits["train"]+=group[:cut]; splits["val"]+=group[cut:]
    for split,items in splits.items():
        for kind in ("images","labels"):
            (output/kind/split).mkdir(parents=True,exist_ok=True)
        for img,rows in items:
            shutil.copy2(img,output/"images"/split/img.name)
            (output/"labels"/split/(img.stem+".txt")).write_text("\n".join(rows)+("\n" if rows else ""))
    (output/"data.yaml").write_text(yaml.safe_dump({"path":str(output.resolve()),"train":"images/train","val":"images/val","names":CLASSES},sort_keys=False))
    return validate(output)

def roboflow(workspace,project,version,output):
    from roboflow import Roboflow
    key=os.environ.get("ROBOFLOW_API_KEY")
    if not key: raise RuntimeError("Set ROBOFLOW_API_KEY in environment—not in code.")
    rf=Roboflow(api_key=key)
    dataset=rf.workspace(workspace).project(project).version(version).download("yolov8",location=output)
    print("Downloaded export:",dataset.location)
    # Roboflow exports train/images, valid/images, test/images. Use its YAML as-is.
    print("Train using --data",Path(dataset.location)/"data.yaml")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); subs=p.add_subparsers(dest="mode",required=True)
    a=subs.add_parser("coco"); a.add_argument("--source",required=True); a.add_argument("--output",required=True)
    a=subs.add_parser("validate"); a.add_argument("--root",required=True)
    a=subs.add_parser("roboflow"); a.add_argument("--workspace",required=True); a.add_argument("--project",required=True); a.add_argument("--version",type=int,required=True); a.add_argument("--output",required=True)
    x=p.parse_args()
    if x.mode=="coco": print(prepare_coco(x.source,x.output))
    elif x.mode=="validate": print(validate(x.root))
    else: roboflow(x.workspace,x.project,x.version,x.output)
