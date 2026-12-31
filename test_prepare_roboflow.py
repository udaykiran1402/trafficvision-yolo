import json
from pathlib import Path
import zipfile
import pytest
import yaml
from prepare_roboflow import prepare

def fixture(path, bad=False):
    with zipfile.ZipFile(path,"w") as z:
        z.writestr("data.yaml",yaml.safe_dump({"names":["Bicycle","Bus","Car","Motorcycle","Traffic-light","Truck"]}))
        for split in ["train","valid","test"]:
            z.writestr(f"{split}/images/{split}.jpg",f"{split} bytes")
            label="2 .5 .5 .25 .25\n4 .5 .5 .2 .2\n1 .2 .2 .8 .2 .8 .8 .2 .8\n"
            if bad and split=="test":label="2 .4 .4 2 .3\n"
            z.writestr(f"{split}/labels/{split}.txt",label)
        z.writestr("train/images/duplicate.jpg","test bytes")
        z.writestr("train/labels/duplicate.txt","2 .5 .5 .25 .25\n")

def test_remap_polygon_filter_and_duplicate(tmp_path):
    z=tmp_path/"data.zip";fixture(z)
    out=tmp_path/"out";prepare(z,out,0,0)
    stats=json.loads((out/"manifest.json").read_text())
    assert stats["removed_duplicate_images"]==1
    assert stats["polygon_to_box"]==3
    assert stats["excluded_class_boxes"]==3
    assert stats["selected_splits"]["train"]["images"]==1
    assert stats["selected_splits"]["test"]["images"]==1
    rows=(out/"labels/test/test.txt").read_text().splitlines()
    assert rows[0].split()[0]=="1"
    assert rows[1].split()[0]=="3"
    assert [float(v) for v in rows[1].split()[1:]]==[.5,.5,.6,.6]
    assert not (out/"images/train/duplicate.jpg").exists()

def test_invalid_boxes_rejected(tmp_path):
    z=tmp_path/"data.zip";fixture(z,bad=True)
    with pytest.raises(ValueError,match="Invalid box"):
        prepare(z,tmp_path/"out",0,0)
