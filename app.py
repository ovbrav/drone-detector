"""Web demo: upload a photo or a short video and see boxes around any drones.

    python app.py            # then open http://127.0.0.1:7860

The same file runs as the Hugging Face Space.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import gradio as gr
import numpy as np

from dronedet.detect import DEFAULT_WEIGHTS, annotate, load_model, predict, process_video, summarize

HERE = Path(__file__).parent
EXAMPLES = sorted(str(p) for p in (HERE / "examples").glob("*.jpg"))
METRICS = HERE / "results_v2" / "metrics.json"


def headline() -> str:
    if not METRICS.exists():
        return ""
    m = json.loads(METRICS.read_text())
    s = m["at_threshold"]["0.25"]
    text = (
        f"**On {m['test_images']:,} held-out test images** (confidence 0.25): precision {s['precision']:.0%} "
        f"(boxes that are real drones), recall {s['recall']:.0%} (drones it finds), "
        f"mAP50 {m['ultralytics']['mAP50']:.0%}. Recall for small drones (under 32x32 pixels): "
        f"{s['recall_by_size']['small']:.0%}."
    )
    neg = m.get("negatives")
    if neg:
        text += (
            f" **On {neg['images']:,} drone-free photos** of birds, planes and kites, it draws a false box on "
            f"{neg['false_alarm_rate']['0.25']:.0%} of them; raise the threshold to 0.5 to cut that to "
            f"{neg['false_alarm_rate']['0.5']:.0%}."
        )
    return text


def detect_image(image: np.ndarray | None, conf: float):
    if image is None:
        return None, "Upload an image first.", []
    model = load_model(str(DEFAULT_WEIGHTS))
    dets = predict(model, image, conf=conf)
    rows = [[i + 1, round(d["score"], 3), *(int(round(v)) for v in d["box"])] for i, d in enumerate(dets)]
    return annotate(image, dets), summarize(dets), rows


def detect_video(video: str | None, conf: float):
    if not video:
        return None, "Upload a video first."
    model = load_model(str(DEFAULT_WEIGHTS))
    out = Path(tempfile.mkdtemp()) / "detections.mp4"
    try:
        stats = process_video(model, video, out, conf=conf)
    except ValueError as exc:
        return None, str(exc)
    share = stats["frames_with_drone"] / stats["frames"]
    msg = (
        f"Processed {stats['frames']} frames (first 10 seconds max). "
        f"Drone seen in {stats['frames_with_drone']} frames ({share:.0%}); "
        f"at most {stats['max_drones']} at once. Model speed: {stats['avg_fps']:.0f} frames per second "
        "on this server."
    )
    return str(out), msg


def build() -> gr.Blocks:
    with gr.Blocks(title="Drone Detector") as demo:
        gr.Markdown(
            "# Drone Detector\n"
            "A YOLO26 object detector fine-tuned to find drones (quadcopters and small "
            "fixed-wing UAVs) in photos and video. Detection only, trained on public data."
        )
        if text := headline():
            gr.Markdown(text)
        conf = gr.Slider(
            0.05,
            0.95,
            value=0.25,
            step=0.05,
            label="Confidence threshold",
            info="Lower finds more drones but draws more false boxes; higher is stricter.",
        )
        with gr.Tab("Image"):
            with gr.Row():
                img_in = gr.Image(type="numpy", label="Your image")
                img_out = gr.Image(type="numpy", label="Detections")
            img_btn = gr.Button("Detect drones", variant="primary")
            img_msg = gr.Markdown()
            table = gr.Dataframe(headers=["#", "confidence", "x1", "y1", "x2", "y2"], label="Boxes (pixels)")
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=img_in, label="Try an example (held-out test images)")
            img_btn.click(detect_image, [img_in, conf], [img_out, img_msg, table])
        with gr.Tab("Video"):
            with gr.Row():
                vid_in = gr.Video(label="Your video (first 10 seconds are used)")
                vid_out = gr.Video(label="Detections")
            vid_btn = gr.Button("Detect drones", variant="primary")
            vid_msg = gr.Markdown()
            vid_btn.click(detect_video, [vid_in, conf], [vid_out, vid_msg])
        gr.Markdown(
            "**Limits.** Trained on daytime, visible-light images. It still sometimes mistakes "
            "airplanes or birds for drones and miss drones that are only a few pixels wide. "
            "Not for safety-critical use. Dataset: Seraphim Drone Detection Dataset (CC BY 4.0). "
            "Model: Ultralytics YOLO26 (AGPL-3.0)."
        )
    return demo


if __name__ == "__main__":
    build().launch()
