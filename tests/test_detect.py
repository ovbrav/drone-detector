import imageio.v2 as imageio
import numpy as np
import pytest

from dronedet import detect


def test_annotate_draws_without_touching_input():
    img = np.full((100, 120, 3), 200, np.uint8)
    out = detect.annotate(img, [{"box": (10, 30, 50, 70), "score": 0.87}])
    assert out.shape == img.shape
    assert (img == 200).all()
    assert (out != 200).any()


def test_annotate_label_near_top_edge():
    img = np.zeros((50, 50, 3), np.uint8)
    detect.annotate(img, [{"box": (0, 0, 20, 20), "score": 0.5}, {"box": (5, 5, 45, 45)}])


def test_summarize():
    assert detect.summarize([]) == "No drones found."
    assert detect.summarize([{"score": 0.91}]) == "Found 1 drone (highest confidence 91%)."
    assert "2 drones" in detect.summarize([{"score": 0.4}, {"score": 0.6}])


def test_process_video_with_fake_model(tmp_path, monkeypatch):
    src = tmp_path / "in.mp4"
    with imageio.get_writer(str(src), fps=10, codec="libx264", macro_block_size=2) as w:
        for i in range(25):
            w.append_data(np.full((64, 80, 3), i * 8, np.uint8))

    calls = []

    def fake_predict(model, frame, conf, imgsz):
        calls.append(frame.shape)
        return [{"box": (1, 1, 20, 20), "score": 0.9}] if len(calls) % 2 else []

    monkeypatch.setattr(detect, "predict", fake_predict)
    dst = tmp_path / "out.mp4"
    stats = detect.process_video(object(), src, dst, max_seconds=2.0)
    fps = stats.pop("avg_fps")
    assert fps > 0
    assert stats == {"frames": 20, "frames_with_drone": 10, "max_drones": 1}
    assert dst.stat().st_size > 0
    assert len(imageio.mimread(str(dst))) == 20


def test_process_video_rejects_garbage(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        detect.process_video(object(), bad, tmp_path / "o.mp4")


def test_draw_fps_stamps_corner():
    img = np.full((120, 160, 3), 255, np.uint8)
    detect.draw_fps(img, 42.4)
    assert (img[10, 10] == 0).all()
