"""End to end: split -> train for 1 epoch -> evaluate, on the tiny fake dataset.
Proves the scripts fit together; the numbers themselves are meaningless."""

import json

import pytest

from dronedet.data import make_split
from dronedet.evaluate import evaluate
from dronedet.train import train


@pytest.mark.slow
def test_split_train_evaluate(raw_dataset, tmp_path):
    info = make_split(raw_dataset, tmp_path / "subset", n_train=20, n_val=5)
    weights = train(
        data=info["yaml"],
        model="yolo26n.yaml",  # random init: no download needed
        epochs=1,
        imgsz=64,
        batch=4,
        device="cpu",
        out=tmp_path / "models" / "m.pt",
        project=str(tmp_path / "runs"),
    )
    assert weights.exists()
    assert json.loads(weights.with_suffix(".json").read_text())["device"] == "cpu"

    out = tmp_path / "results"
    m = evaluate(weights, tmp_path / "subset" / "data.yaml", imgsz=64, out=out, device="cpu")
    assert m["test_images"] == 10
    assert set(m["at_threshold"]) == {"0.1", "0.25", "0.4", "0.5", "0.6", "0.75"}
    assert (out / "metrics.md").read_text().startswith("# Evaluation results")
    assert m["leakage_check"]["near_duplicate_test_images"] >= 0
