import csv

import pytest

from dronedet import benchmark
from dronedet.negatives import read_manifest, select


def _coco(images, anns):
    return {
        "images": [{"id": i, "file_name": f"{i:012d}.jpg", "license": lic, "flickr_url": f"u{i}"} for i, lic in images],
        "annotations": [{"image_id": i, "category_id": c} for i, c in anns],
    }


def test_select_balances_and_dedupes():
    ann = _coco(
        [(1, 4), (2, 1), (3, 5), (4, 4), (5, 4)],
        [(1, 16), (1, 5), (2, 5), (3, 38), (4, 1), (5, 16)],  # image 4 is a person only
    )
    picked = select({"val2017": ann}, per_category=5)
    files = [r["file"] for r in picked]
    assert len(files) == len(set(files)) == 4
    cats = {r["file"]: r["category"] for r in picked}
    assert cats["000000000001.jpg"] == "bird"  # bird wins over airplane
    assert cats["000000000003.jpg"] == "kite"
    assert "000000000004.jpg" not in cats


def test_select_caps_per_category():
    ann = _coco([(i, 4) for i in range(1, 11)], [(i, 16) for i in range(1, 11)])
    assert len(select({"val2017": ann}, per_category=3)) == 3
    assert select({"val2017": ann}, per_category=3, seed=1) == select({"val2017": ann}, per_category=3, seed=1)


def test_read_manifest(tmp_path):
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "split", "category", "license", "flickr_url"])
        w.writeheader()
        w.writerow({"file": "a.jpg", "split": "val2017", "category": "bird", "license": 4, "flickr_url": "x"})
    assert read_manifest(tmp_path)["a"]["category"] == "bird"


def test_benchmark_markdown_reports_failures_honestly():
    md = benchmark.to_markdown(
        {
            "machine": "Test chip",
            "imgsz": 640,
            "timed_images": 5,
            "accuracy_images": 5,
            "formats": [
                {
                    "name": "PyTorch",
                    "device": "cpu",
                    "size_mb": 5.4,
                    "inference_ms": 20.0,
                    "end_to_end_ms": 25.0,
                    "mAP50": 0.9,
                    "recall": 0.8,
                    "small_recall": None,
                },
                {"name": "Core ML INT8", "device": "ane", "error": "RuntimeError: boom"},
            ],
        }
    )
    assert "| PyTorch | cpu | 5.4 | 20.0 | 25.0 | 40 | 90.0% | 80.0% | n/a |" in md
    assert "failed: RuntimeError: boom" in md


@pytest.mark.slow
def test_benchmark_runs_on_cpu(raw_dataset, tmp_path, monkeypatch):
    from dronedet.data import make_split
    from dronedet.train import train

    info = make_split(raw_dataset, tmp_path / "subset", n_train=10, n_val=5)
    w = train(
        data=info["yaml"],
        model="yolo26n.yaml",
        epochs=1,
        imgsz=64,
        batch=4,
        device="cpu",
        out=tmp_path / "m.pt",
        project=str(tmp_path / "runs"),
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(benchmark.platform, "system", lambda: "Linux")  # skip Core ML
    monkeypatch.setattr("dronedet.train.pick_device", lambda: "cpu")
    r = benchmark.run(w, tmp_path / "subset" / "data.yaml", imgsz=64, n_time=3, n_acc=4, out=tmp_path / "res")
    names = [f["name"] for f in r["formats"]]
    assert names[0] == "PyTorch"
    assert (tmp_path / "res" / "speed.md").exists()
    for f in r["formats"]:
        assert "error" in f or f["inference_ms"] > 0


def test_select_excludes_test_photos():
    ann = _coco([(i, 4) for i in range(1, 7)], [(i, 16) for i in range(1, 7)])
    test = select({"val2017": ann}, per_category=3, seed=0)
    train = select({"val2017": ann}, per_category=10, seed=1, exclude={r["file"] for r in test})
    assert len(train) == 3
    assert not {r["file"] for r in train} & {r["file"] for r in test}
