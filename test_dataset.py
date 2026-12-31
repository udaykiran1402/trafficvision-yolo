from pathlib import Path
import pytest
import yaml
from dataset import validate

def sample(root):
    for split in ("train","val"):
        for kind in ("images","labels"):
            (root/kind/split).mkdir(parents=True)
        (root/"images"/split/"a.jpg").touch()
        (root/"labels"/split/"a.txt").write_text("0 0.5 0.5 0.3 0.2\n")
    (root/"data.yaml").write_text(yaml.safe_dump({"names":["car"]}))
    return root

def test_validate_valid(tmp_path):
    assert validate(sample(tmp_path))["val"]["boxes"]==1

def test_validate_invalid_box(tmp_path):
    root=sample(tmp_path)
    (root/"labels"/"val"/"a.txt").write_text("0 0.5 0.5 1.5 0.2")
    with pytest.raises(ValueError,match="Invalid YOLO box"):
        validate(root)

def test_validate_missing_label(tmp_path):
    root=sample(tmp_path)
    (root/"labels"/"val"/"a.txt").unlink()
    with pytest.raises(ValueError,match="Missing label"):
        validate(root)
