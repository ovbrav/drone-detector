import numpy as np

import app
from dronedet import detect


def test_ui_builds():
    assert app.build() is not None


def test_detect_image_uses_model(monkeypatch):
    monkeypatch.setattr(app, "load_model", lambda w: "model")
    monkeypatch.setattr(app, "predict", lambda m, img, conf: [{"box": (1, 2, 30, 40), "score": 0.8}])
    img, msg, rows = app.detect_image(np.zeros((50, 50, 3), np.uint8), 0.25)
    assert img.shape == (50, 50, 3)
    assert msg.startswith("Found 1 drone")
    assert rows == [[1, 0.8, 1, 2, 30, 40]]


def test_detect_image_handles_missing_upload():
    assert app.detect_image(None, 0.25)[1] == "Upload an image first."
    assert app.detect_video(None, 0.25)[1] == "Upload a video first."


def test_detect_video_reports_bad_file(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "load_model", lambda w: "model")
    bad = tmp_path / "x.mp4"
    bad.write_bytes(b"nope")
    out, msg = app.detect_video(str(bad), 0.25)
    assert out is None and "Could not read" in msg


def test_headline_from_metrics(tmp_path, monkeypatch):
    import json

    m = {
        "test_images": 8349,
        "ultralytics": {"mAP50": 0.9},
        "at_threshold": {"0.25": {"precision": 0.91, "recall": 0.85, "recall_by_size": {"small": 0.6}}},
        "negatives": {"images": 1050, "false_alarm_rate": {"0.25": 0.188, "0.5": 0.089}},
    }
    p = tmp_path / "metrics.json"
    p.write_text(json.dumps(m))
    monkeypatch.setattr(app, "METRICS", p)
    text = app.headline()
    assert "8,349" in text and "small drones (under 32x32 pixels): 60%" in text and "to 9%" in text
    monkeypatch.setattr(app, "METRICS", tmp_path / "missing.json")
    assert app.headline() == ""


def test_detect_module_default_weights_path():
    assert str(detect.DEFAULT_WEIGHTS).endswith(".pt")
