"""RF-DETR inference: save detections, export ONNX, measure speed.

    python -m dronedet.rfdetr_detect predict --weights models/drone-rfdetr-small.pth \
        --images data/external_svanstrom/images --out results_rfdetr/preds/external.json
    python -m dronedet.rfdetr_detect export --weights models/drone-rfdetr-small.pth --out models/drone-rfdetr-small.onnx
    python -m dronedet.rfdetr_detect speed --weights models/drone-rfdetr-small.pth \
        --onnx models/drone-rfdetr-small.onnx --images data/subset_v2/test/images

Detections are written in the same JSON format as scripts/predict_yolo.py, so
both models are scored by scripts/score_predictions.py. No Ultralytics code.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .rfdetr_train import model_class

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def load(weights: Path, size: str | None = None, resolution: int | None = None, device: str | None = None):
    """Load a fine-tuned checkpoint. Size and resolution default to the .json written by training."""
    info_path = Path(weights).with_suffix(".json")
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    size = size or info.get("architecture", "RF-DETR small").split()[-1]
    resolution = resolution or info.get("resolution")
    kwargs = {"pretrain_weights": str(weights)}
    if resolution:
        kwargs["resolution"] = resolution
    if device:
        kwargs["device"] = device
    model = model_class(size)(**kwargs)
    return model, model.model_config.resolution


def to_rows(det) -> list[list[float]]:
    """supervision.Detections -> [[x1, y1, x2, y2, score], ...] for class 0 (drone)."""
    rows = []
    for box, score, cls in zip(det.xyxy.tolist(), det.confidence.tolist(), det.class_id.tolist(), strict=True):
        if int(cls) == 0:
            rows.append([round(v, 2) for v in box] + [round(float(score), 4)])
    return rows


def predict_folder(
    weights: Path, images: Path, out: Path, floor: float = 0.01, batch: int = 8, device: str | None = None
) -> dict:
    model, resolution = load(weights, device=device)
    paths = list_images(images)
    preds = {}
    start = time.time()
    for i in range(0, len(paths), batch):
        chunk = paths[i : i + batch]
        imgs = [Image.open(p).convert("RGB") for p in chunk]
        dets = model.predict(imgs, threshold=floor, include_source_image=False, antialias=True)
        if not isinstance(dets, list):
            dets = [dets]
        for p, d in zip(chunk, dets, strict=True):
            preds[p.name] = to_rows(d)
        if i % (batch * 125) == 0:
            print(f"{i}/{len(paths)}  {time.time() - start:.0f}s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {"model": str(weights), "imgsz": resolution, "floor": floor, "preds": preds}
    out.write_text(json.dumps(result))
    print(f"saved {out} ({len(preds)} images, {time.time() - start:.0f}s)")
    return result


def export_onnx(weights: Path, out: Path) -> Path:
    import shutil
    import tempfile

    model, resolution = load(weights, device="cpu")  # CPU, so export never touches the GPU
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(model.export(output_dir=tmp, format="onnx", verbose=False))
        if path.is_dir():
            path = next(path.glob("*.onnx"))
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB, {resolution}x{resolution})")
    return out


class OnnxDetector:
    """RF-DETR ONNX model on ONNX Runtime: resize, normalise, run, decode. No PyTorch."""

    def __init__(self, path: Path, providers=("CPUExecutionProvider",)):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=list(providers))
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.size = int(inp.shape[-1])
        self.output_names = [o.name for o in self.session.get_outputs()]

    def preprocess(self, image_rgb: np.ndarray) -> np.ndarray:
        import cv2

        # Square resize (RF-DETR stretches, it doesn't letterbox); INTER_AREA is the antialiased
        # downscale, matching the torchvision antialias=True resize used in training.
        x = cv2.resize(image_rgb, (self.size, self.size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return x.transpose(2, 0, 1)[None]

    def __call__(self, image_rgb: np.ndarray, floor: float = 0.01, top_k: int = 100) -> list[list[float]]:
        h, w = image_rgb.shape[:2]
        raw = self.session.run(None, {self.input_name: self.preprocess(image_rgb)})
        outs = dict(zip(self.output_names, raw, strict=True))
        boxes = outs.get("dets", list(outs.values())[0])[0]  # (Q, 4) cx, cy, w, h in 0-1
        logits = outs.get("labels", list(outs.values())[1])[0]  # (Q, classes)
        scores = 1.0 / (1.0 + np.exp(-logits[:, 0]))  # class 0 = drone
        order = np.argsort(-scores)[:top_k]
        rows = []
        for q in order:
            s = float(scores[q])
            if s < floor:
                break
            cx, cy, bw, bh = boxes[q]
            x1, y1, x2, y2 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
            rows.append([round(float(v), 2) for v in (x1, y1, x2, y2)] + [round(s, 4)])
        return rows


def predict_folder_onnx(onnx_path: Path, images: list[Path], floor: float = 0.01) -> dict:
    det = OnnxDetector(onnx_path)
    return {p.name: det(np.asarray(Image.open(p).convert("RGB")), floor) for p in images}


def speed(
    weights: Path | None,
    onnx_path: Path | None,
    images: Path,
    n: int = 200,
    warmup: int = 10,
    devices: tuple[str, ...] = ("mps", "cpu"),
) -> dict:
    """Median end-to-end ms per image (read image already in memory -> boxes), batch 1."""
    paths = list_images(images)[: n + warmup]
    imgs = [Image.open(p).convert("RGB") for p in paths]
    result = {"images": n}

    def timed(fn):
        for im in imgs[:warmup]:
            fn(im)
        times = []
        for im in imgs[warmup:]:
            t = time.perf_counter()
            fn(im)
            times.append((time.perf_counter() - t) * 1000)
        return round(float(np.median(times)), 1)

    if weights is not None:
        import torch

        model, res = load(weights, device="cpu")
        for device in devices:
            if device == "mps" and not torch.backends.mps.is_available():
                continue
            model.model.device = torch.device(device)
            model.model.model.to(device)
            # The optimized predictor RF-DETR recommends for inference (eager, fixed resolution).
            predictor = model.inference(compile=False)

            def run(im, predictor=predictor, device=device):
                predictor.predict(im, threshold=0.25, include_source_image=False, antialias=True)
                if device == "mps":
                    torch.mps.synchronize()

            result[f"pytorch_{device}_ms"] = timed(run)
            del predictor
        result["resolution"] = res
    if onnx_path is not None:
        det = OnnxDetector(onnx_path)
        arrays = {id(im): np.asarray(im) for im in imgs}
        result["onnx_cpu_ms"] = timed(lambda im: det(arrays[id(im)], 0.25))
        result["onnx_mb"] = round(Path(onnx_path).stat().st_size / 1e6, 1)
    print(json.dumps(result, indent=2))
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--weights", type=Path, default=None, help="PyTorch checkpoint (or give --onnx)")
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--floor", type=float, default=0.01)
    p.add_argument("--onnx", type=Path, default=None, help="use this ONNX file on CPU instead of PyTorch")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default=None, help="mps, cpu ... (default: auto)")
    e = sub.add_parser("export")
    e.add_argument("--weights", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("speed")
    s.add_argument("--weights", type=Path, default=None)
    s.add_argument("--onnx", type=Path, default=None)
    s.add_argument("--images", type=Path, required=True)
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--out", type=Path, default=None)
    s.add_argument("--devices", default="mps,cpu", help="PyTorch devices to time, comma-separated")
    args = ap.parse_args(argv)

    if args.cmd == "predict":
        if args.onnx:
            paths = list_images(args.images)[: args.limit]
            preds = predict_folder_onnx(args.onnx, paths, args.floor)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps({"model": str(args.onnx), "floor": args.floor, "preds": preds}))
        else:
            predict_folder(args.weights, args.images, args.out, args.floor, device=args.device)
    elif args.cmd == "export":
        export_onnx(args.weights, args.out)
    else:
        r = speed(args.weights, args.onnx, args.images, args.n, devices=tuple(args.devices.split(",")))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(r, indent=2) + "\n")


if __name__ == "__main__":
    main()
