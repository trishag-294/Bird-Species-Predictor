"""Builds a tiny fake CUB-200-2011 folder so tests run in seconds without the real dataset."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

N_CLASSES, PER_CLASS, N_ATTR = 4, 10, 312


def image_bytes(fmt="JPEG", size=(128, 128), color=(120, 80, 40)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def cfg():
    from src.config import load_config
    return load_config("does-not-exist.json")  # pure defaults


@pytest.fixture
def fake_cub(tmp_path):
    rng = np.random.default_rng(0)
    d = tmp_path / "CUB_200_2011"
    (d / "attributes").mkdir(parents=True)
    classes, images, labels, split, attrs = [], [], [], [], []
    img_id = 0
    for c in range(1, N_CLASSES + 1):
        name = f"{c:03d}.Fake_Bird_{c}"
        classes.append(f"{c} {name}")
        (d / "images" / name).mkdir(parents=True)
        signature = rng.random(N_ATTR) < 0.3  # each class has its own attribute pattern
        for k in range(PER_CLASS):
            img_id += 1
            rel = f"{name}/img_{k}.jpg"
            (d / "images" / rel).write_bytes(image_bytes(color=(c * 50, 80, 40)))
            images.append(f"{img_id} {rel}")
            labels.append(f"{img_id} {c}")
            split.append(f"{img_id} {1 if k < 7 else 0}")
            noisy = signature ^ (rng.random(N_ATTR) < 0.05)
            for a in range(N_ATTR):
                attrs.append(f"{img_id} {a + 1} {int(noisy[a])} 3 0.0")
    attrs.append("7 2 1 3  0 0.0")  # malformed line like the real file has
    for fname, rows in [("classes.txt", classes), ("images.txt", images),
                        ("image_class_labels.txt", labels), ("train_test_split.txt", split)]:
        (d / fname).write_text("\n".join(rows) + "\n")
    (d / "attributes" / "image_attribute_labels.txt").write_text("\n".join(attrs) + "\n")

    config = {"data_dir": str(d), "model_dir": str(tmp_path / "models"),
              "report_dir": str(tmp_path / "reports"), "rf_n_estimators": 50}
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(config))
    return d, cfg_path
