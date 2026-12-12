"""Batch-1 speed of the YOLO v3 model, measured the same way as dronedet/rfdetr_detect.py speed:
wall-clock around one predict call on an image already in memory (resize + model + box
decoding), median over 200 Seraphim test images after 10 warm-up images.

    python scripts/speed_yolo.py --weights models/drone-yolo26n-v3.pt --out results_rfdetr/speed_yolo_v3.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dronedet.evaluate import list_images  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=Path("models/drone-yolo26n-v3.pt"))
    ap.add_argument("--images", type=Path, default=Path("data/subset_v2/test/images"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--devices", default="mps,cpu", help="PyTorch devices to time, comma-separated")
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    warmup = 10
    imgs = [cv2.imread(str(p)) for p in list_images(args.images)[: args.n + warmup]]
    onnx_path = args.weights.with_suffix(".onnx")
    if not onnx_path.exists():
        onnx_path = Path(YOLO(str(args.weights)).export(format="onnx", imgsz=args.imgsz, device="cpu", verbose=False))

    def timed(model, device):
        for im in imgs[:warmup]:
            model.predict(im, imgsz=args.imgsz, device=device, conf=0.25, verbose=False)
        t = []
        for im in imgs[warmup:]:
            s = time.perf_counter()
            model.predict(im, imgsz=args.imgsz, device=device, conf=0.25, verbose=False)
            t.append((time.perf_counter() - s) * 1000)
        return round(float(np.median(t)), 1)

    result = {"images": args.n, "resolution": args.imgsz}
    for device in args.devices.split(","):
        result[f"pytorch_{device}_ms"] = timed(YOLO(str(args.weights)), device)
    result["onnx_cpu_ms"] = timed(YOLO(str(onnx_path), task="detect"), "cpu")
    result["onnx_mb"] = round(onnx_path.stat().st_size / 1e6, 1)
    result["pt_mb"] = round(args.weights.stat().st_size / 1e6, 1)
    print(json.dumps(result, indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
