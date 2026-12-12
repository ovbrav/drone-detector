import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dronedet.rfdetr_data import convert_split
from dronedet.scoring import load_ground_truth, read_groups, score

ROOT = Path(__file__).resolve().parent.parent


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_set(tmp_path, items):
    """items: {stem: (yolo label text or None, group)}; 100x100 images."""
    (tmp_path / "images").mkdir(parents=True)
    (tmp_path / "labels").mkdir()
    rows = ["file,group"]
    for stem, (label, group) in items.items():
        Image.new("RGB", (100, 100)).save(tmp_path / "images" / f"{stem}.jpg")
        if label is not None:
            (tmp_path / "labels" / f"{stem}.txt").write_text(label)
        rows.append(f"{stem}.jpg,{group}")
    (tmp_path / "manifest.csv").write_text("\n".join(rows) + "\n")
    return tmp_path / "images"


def test_score_counts_hits_false_alarms_and_groups(tmp_path):
    pytest.importorskip("pycocotools")
    images = make_set(
        tmp_path,
        {
            "a": ("0 0.5 0.5 0.2 0.2\n", "close"),  # drone at (40, 40, 60, 60)
            "b": ("0 0.5 0.5 0.2 0.2\n", "far"),
            "c": ("", "bird"),  # drone-free
            "d": (None, "plane"),  # drone-free, no label file
        },
    )
    gt = load_ground_truth(images)
    preds = {
        "a.jpg": [[40, 40, 60, 60, 0.9]],  # hit
        "b.jpg": [[0, 0, 5, 5, 0.8]],  # miss + false box
        "c.jpg": [[10, 10, 20, 20, 0.3]],  # false alarm at 0.25, not at 0.5
        "d.jpg": [],
    }
    groups = read_groups(images, "group")
    r = score(preds, gt, 0.25, groups=groups, map_on="positives")
    at = r["at_threshold"]["0.25"]
    assert (at["true_positives"], at["false_positives"], at["missed"]) == (1, 1, 1)
    assert r["recall_by_group"] == {"close": {"drones": 1, "recall": 1.0}, "far": {"drones": 1, "recall": 0.0}}
    assert r["false_alarm_rate"]["0.25"] == 0.5
    assert r["false_alarm_rate"]["0.5"] == 0.0
    assert r["false_alarm_by_group"]["bird"]["false_alarm_rate"] == 1.0
    assert 0.4 < r["mAP50"] <= 0.6  # one of two drones found, at the top score


def test_loose_iou_counts_tight_box_inside_loose_label(tmp_path):
    pytest.importorskip("pycocotools")
    images = make_set(tmp_path, {"a": ("0 0.5 0.5 0.4 0.4\n", "x")})  # label (30, 30, 70, 70)
    gt = load_ground_truth(images)
    preds = {"a.jpg": [[45, 45, 55, 55, 0.9]]}  # tight box, IoU 100/1600
    r = score(preds, gt, 0.25, loose_iou=0.05)
    assert r["at_threshold"]["0.25"]["recall"] == 0.0
    assert r["at_threshold_iou0.05"]["recall"] == 1.0
    assert r["AP5"] == pytest.approx(1.0)


def test_rfdetr_data_keeps_background_images(tmp_path):
    images = make_set(tmp_path / "src", {"a": ("0 0.5 0.5 0.2 0.2\n", "x"), "b": ("", "y")})
    stats = convert_split(images.parent, tmp_path / "out")
    assert stats == {"images": 2, "boxes": 1, "background_images": 1}
    coco = json.loads((tmp_path / "out" / "_annotations.coco.json").read_text())
    assert coco["annotations"][0]["bbox"] == [40.0, 40.0, 20.0, 20.0]
    assert (tmp_path / "out" / "b.jpg").exists()


def test_external_label_helpers():
    prep = load_script("prepare_external")
    # MATLAB [x y w h] (1-based already shifted) -> clipped corners
    assert prep.clip_box([630, 10, 20, 10], 640, 512) == (630, 10, 640, 20)
    assert prep.clip_box([700, 10, 20, 10], 640, 512) is None
    # plain matrix and the struct-with-Position variant both read as (k, 4)
    assert prep._boxes(np.array([[1, 2, 3, 4]])).shape == (1, 4)
    struct = np.array([(np.array([[1.0, 2, 3, 4], [5, 6, 7, 8]]), "id")], dtype=[("Position", "O"), ("LabelUIDs", "O")])
    assert prep._boxes(struct).shape == (2, 4)
    assert prep._boxes(np.zeros((0, 0))).shape == (0, 4)


def test_leakage_residual_ignores_smooth_sky_but_catches_copies():
    leak = load_script("check_external_leakage")
    ramp = np.tile(np.linspace(80, 200, 128, dtype=np.uint8), (128, 1))
    sky_a = np.stack([ramp] * 3, -1).copy()
    sky_b = sky_a.copy()
    sky_a[60:64, 30:36] = 20  # a small dark object
    sky_b[20:24, 90:96] = 20  # a different one elsewhere
    a, b = Image.fromarray(sky_a), Image.fromarray(sky_b)
    same = float((leak.residual(a) * leak.residual(a.resize((256, 256)))).sum())
    other = float((leak.residual(a) * leak.residual(b)).sum())
    assert same > 0.9
    assert other < 0.5
    assert leak.dhash_image(a) == leak.dhash_image(b) or bin(leak.dhash_image(a) ^ leak.dhash_image(b)).count("1") <= 4
