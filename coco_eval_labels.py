"""Map the vehicle dataset labels back to COCO IDs to evaluate pretrained models."""
import argparse
import shutil
from pathlib import Path
from ultralytics import YOLO
import yaml

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True);p.add_argument("--output",required=True)
    a=p.parse_args()
    src,root=Path(a.source),Path(a.output)
    if root.exists() and any(root.iterdir()):raise ValueError("Output must be empty")
    rev=[1,2,3,5,7]
    root.mkdir(parents=True,exist_ok=True)
    for split in ("train","val"):
        (root/"labels"/split).mkdir(parents=True,exist_ok=True)
        shutil.copytree(src/"images"/split,root/"images"/split,dirs_exist_ok=True)
        for f in (src/"labels"/split).glob("*.txt"):
            rows=[" ".join([str(rev[int(l.split()[0])]), *l.split()[1:]]) for l in f.read_text().splitlines() if l.strip()]
            (root/"labels"/split/f.name).write_text("\n".join(rows))
    names=YOLO("yolo11n.pt").names
    (root/"data.yaml").write_text(yaml.safe_dump(dict(path=str(root.resolve()),train="images/train",val="images/val",names=names)))
