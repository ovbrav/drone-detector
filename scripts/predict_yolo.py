"""Save a YOLO model's raw detections for a folder of images.

    python scripts/predict_yolo.py --weights models/drone-yolo26n-v3.pt \
        --images data/external_svanstrom/images --out results_external/preds_yolo_v3.json

Output: {"model": ..., "imgsz": ..., "floor": ..., "preds": {file name: [[x1, y1, x2, y2, score], ...]}}
in original-image pixels. Scoring is done separately by scripts/score_predictions.py,
which is model-agnostic, so YOLO and RF-DETR are scored by the same code.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dronedet.evaluate import list_images  # noqa: E402
from dronedet.train import pick_device  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=Path("models/drone-yolo26n-v3.pt"))
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--floor", type=float, default=0.01, help="lowest confidence kept (for mAP)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    from ultralytics import YOLO

    device = args.device or pick_device()
    model = YOLO(str(args.weights))
    images = list_images(args.images)
    preds = {}
    start = time.time()
    for i, path in enumerate(images):
        img = cv2.imread(str(path))
        res = model.predict(img, conf=args.floor, imgsz=args.imgsz, verbose=False, device=device, max_det=100)[0]
        preds[path.name] = [
            [round(v, 2) for v in box] + [round(float(s), 4)]
            for box, s in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), strict=True)
        ]
        if i % 1000 == 0:
            print(f"{i}/{len(images)}  {time.time() - start:.0f}s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"model": str(args.weights), "imgsz": args.imgsz, "floor": args.floor, "preds": preds})
    )
    print(f"saved {args.out} ({len(preds)} images, {time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
