"""Run the detector on images and videos, and draw the results.

Kept separate from the web app so the same code is used by the app, the
evaluation script and the tests.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

DEFAULT_WEIGHTS = Path(os.environ.get("DRONE_WEIGHTS", "models/drone-yolo26n-v3.pt"))
BOX_COLOR = (255, 64, 64)  # RGB
GT_COLOR = (64, 220, 64)


@lru_cache(maxsize=2)
def load_model(weights: str | Path = DEFAULT_WEIGHTS):
    from ultralytics import YOLO

    return YOLO(str(weights))


def predict(model, image_rgb: np.ndarray, conf: float = 0.25, imgsz: int = 640) -> list[dict]:
    """Detect drones in one RGB image. Returns a list of
    {"box": (x1, y1, x2, y2), "score": float} sorted by score."""
    # Ultralytics expects numpy images in BGR order (OpenCV's convention).
    result = model.predict(image_rgb[:, :, ::-1], conf=conf, imgsz=imgsz, verbose=False)[0]
    boxes = result.boxes
    dets = [
        {"box": tuple(float(v) for v in xyxy), "score": float(s)}
        for xyxy, s in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), strict=True)
    ]
    return sorted(dets, key=lambda d: -d["score"])


def annotate(image_rgb: np.ndarray, dets, color=BOX_COLOR, label: str = "drone") -> np.ndarray:
    """Return a copy of the image with a box and score drawn for each detection."""
    out = np.ascontiguousarray(image_rgb.copy())
    h, w = out.shape[:2]
    thick = max(2, round(min(h, w) / 300))
    font_scale = max(0.5, min(h, w) / 900)
    for d in dets:
        x1, y1, x2, y2 = (int(round(v)) for v in d["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        text = f"{label} {d['score']:.2f}" if "score" in d else label
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ty = y1 - 4 if y1 - th - base - 4 > 0 else y2 + th + 4
        cv2.rectangle(out, (x1, ty - th - base), (x1 + tw + 4, ty + base), color, -1)
        white = (255, 255, 255)
        cv2.putText(out, text, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, white, 1, cv2.LINE_AA)
    return out


def draw_fps(image_rgb: np.ndarray, fps: float) -> np.ndarray:
    """Stamp the model's measured speed in the top-left corner (in place)."""
    h, w = image_rgb.shape[:2]
    scale = max(0.5, min(h, w) / 700)
    text = f"{fps:.0f} FPS"
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(image_rgb, (6, 6), (16 + tw, 16 + th + base), (0, 0, 0), -1)
    cv2.putText(image_rgb, text, (11, 11 + th), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return image_rgb


def summarize(dets) -> str:
    if not dets:
        return "No drones found."
    best = max(d["score"] for d in dets)
    noun = "drone" if len(dets) == 1 else "drones"
    return f"Found {len(dets)} {noun} (highest confidence {best:.0%})."


def process_video(
    model,
    src: str | Path,
    dst: str | Path,
    conf: float = 0.25,
    imgsz: int = 640,
    max_seconds: float = 10.0,
    max_width: int = 960,
) -> dict:
    """Detect drones in every frame of the first max_seconds of a video and
    write an annotated H.264 MP4 that browsers can play.

    Each frame is stamped with the detector's speed in frames per second
    (model time only, smoothed), so viewers see how fast it runs.

    Returns {"frames", "frames_with_drone", "max_drones", "avg_fps"}.
    """
    import time

    import imageio.v2 as imageio

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError("Could not read that video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    limit = int(fps * max_seconds)
    writer = imageio.get_writer(
        str(dst), fps=fps, codec="libx264", quality=7, pixelformat="yuv420p", macro_block_size=2
    )
    stats = {"frames": 0, "frames_with_drone": 0, "max_drones": 0}
    total_time, smooth = 0.0, None
    try:
        while stats["frames"] < limit:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame = frame_bgr[:, :, ::-1]
            h, w = frame.shape[:2]
            if w > max_width:
                frame = cv2.resize(frame, (max_width, round(h * max_width / w)))
            t0 = time.perf_counter()
            dets = predict(model, frame, conf=conf, imgsz=imgsz)
            dt = max(time.perf_counter() - t0, 1e-6)
            total_time += dt
            smooth = 1 / dt if smooth is None else 0.9 * smooth + 0.1 / dt
            writer.append_data(draw_fps(annotate(frame, dets), smooth))
            stats["frames"] += 1
            stats["frames_with_drone"] += bool(dets)
            stats["max_drones"] = max(stats["max_drones"], len(dets))
    finally:
        cap.release()
        writer.close()
    if stats["frames"] == 0:
        raise ValueError("That video has no readable frames.")
    stats["avg_fps"] = round(stats["frames"] / total_time, 1)
    return stats
