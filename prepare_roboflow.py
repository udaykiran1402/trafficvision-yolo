"""Prepare five-class vehicle YOLO data from the Roboflow Traffic-Vehicle v2 ZIP."""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
import zipfile
import yaml

CLASSES = ["bicycle", "car", "motorcycle", "bus", "truck"]
ALIASES = {"bicycle":"bicycle","car":"car","motorcycle":"motorcycle","motorbike":"motorcycle","bus":"bus","truck":"truck"}
SPLITS = {"train":"train", "valid":"val", "test":"test"}
EXTS = {".jpg",".jpeg",".png",".webp"}

def select(items, limit, seed):
    if limit <= 0 or len(items)<=limit: return items
    rng=random.Random(seed)
    rng.shuffle(items)
    chosen=[]; seen=set()
    # Ensure representation for rarer classes, then fill remaining slots.
    availability=Counter(k for i in items for k in i["classes"])
    for cid,count in sorted(availability.items(),key=lambda p:p[1]):
        candidates=[i for i in items if cid in i["classes"] and i["stem"] not in seen]
        for i in candidates[:min(30,max(1,limit//10))]:
            if len(chosen)>=limit:break
            chosen.append(i);seen.add(i["stem"])
    for i in items:
        if len(chosen)>=limit:break
        if i["stem"] not in seen:
            chosen.append(i);seen.add(i["stem"])
    return chosen

def prepare(archive, out, train_limit, val_limit):
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise ValueError("Destination must be empty")
    out.mkdir(parents=True,exist_ok=True)
    stats={"classes":CLASSES,"source":"Roboflow Universe / krissz / traffic-vehicle-7lcvb / v2","license":"CC BY 4.0",
           "original_splits":{},"selected_splits":{},"removed_duplicate_images":0,"excluded_class_boxes":0,"polygon_to_box":0}
    seen=set()
    with zipfile.ZipFile(archive) as z:
        names=set(z.namelist())
        conf=yaml.safe_load(z.read("data.yaml"))
        source_names=conf["names"]
        if isinstance(source_names,dict):source_names=[source_names[k] for k in sorted(source_names)]
        mapping={i:CLASSES.index(ALIASES[n.lower().strip()]) for i,n in enumerate(source_names) if n.lower().strip() in ALIASES}
        # Keep held-out images before training if identical content occurs across splits.
        for original in ["test","valid","train"]:
            split=SPLITS[original]
            files=sorted(n for n in names if n.startswith(original+"/images/") and Path(n).suffix.lower() in EXTS)
            stats["original_splits"][split]=len(files)
            items=[]
            for n in files:
                image=z.read(n);digest=hashlib.sha256(image).hexdigest()
                if digest in seen:
                    stats["removed_duplicate_images"]+=1;continue
                seen.add(digest)
                stem=Path(n).stem
                label=original+"/labels/"+stem+".txt"
                if label not in names:raise ValueError(f"Missing annotation {label}")
                rows=[]
                for row in z.read(label).decode().splitlines():
                    if not row.strip():continue
                    parts=row.split()
                    cid=int(parts[0])
                    if len(parts)==5:
                        x,y,w,h=map(float,parts[1:])
                    elif len(parts)>=7 and (len(parts)-1)%2==0:
                        coords=list(map(float,parts[1:]));xs,ys=coords[::2],coords[1::2]
                        if not all(0<=v<=1 for v in coords):raise ValueError(f"Invalid polygon: {label}")
                        x=(min(xs)+max(xs))/2;y=(min(ys)+max(ys))/2;w=max(xs)-min(xs);h=max(ys)-min(ys)
                        stats["polygon_to_box"]+=1
                    else:raise ValueError(f"Not a detection or polygon row: {label}")
                    if not 0<=cid<len(source_names) or not all(0<=p<=1 for p in (x,y,w,h)) or w<=0 or h<=0:raise ValueError(f"Invalid box: {label} {row}")
                    if cid not in mapping:
                        stats["excluded_class_boxes"]+=1;continue
                    rows.append(f"{mapping[cid]} {x:.8f} {y:.8f} {w:.8f} {h:.8f}")
                items.append(dict(stem=stem,image=n,rows=rows,classes={int(r.split()[0]) for r in rows}))
            limit=train_limit if split=="train" else val_limit if split=="val" else 0
            selected=select(items,limit,42)
            counts=Counter(int(r.split()[0]) for i in selected for r in i["rows"])
            for kind in ("images","labels"):(out/kind/split).mkdir(parents=True,exist_ok=True)
            for i in selected:
                (out/"images"/split/Path(i["image"]).name).write_bytes(z.read(i["image"]))
                (out/"labels"/split/(i["stem"]+".txt")).write_text("\n".join(i["rows"])+("\n" if i["rows"] else ""))
            stats["selected_splits"][split]={"images":len(selected),"boxes":sum(counts.values()),"class_counts":{CLASSES[k]:counts[k] for k in range(len(CLASSES))}}
    (out/"data.yaml").write_text(yaml.safe_dump(dict(path=str(out.resolve()),train="images/train",val="images/val",test="images/test",names=CLASSES),sort_keys=False))
    (out/"manifest.json").write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True);p.add_argument("--output",required=True)
    p.add_argument("--train-limit",type=int,default=400)
    p.add_argument("--val-limit",type=int,default=100)
    a=p.parse_args()
    prepare(a.archive,a.output,a.train_limit,a.val_limit)
