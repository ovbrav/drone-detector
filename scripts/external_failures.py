"""Draw typical external-set failures of both models side by side.

    python scripts/external_failures.py \
        --a results_external/preds/yolo_v3_external.json --a-threshold 0.25 --a-name "YOLO v3" \
        --b results_rfdetr/preds/external.json --b-threshold 0.4 --b-name "RF-DETR S" \
        --out results_external/failures.jpg

One row per case: airplane, bird and helicopter frames where model A raised a
false alarm, and a distant drone that model A missed (no box with IoU >= 0.1).
Each row shows model A on the left and model B on the right on the same
frame. Green = label, red = model box with its confidence. Frames are
picked at random (fixed seed) from each case, not cherry-picked. The images
are from the Svanström dataset (CC0).
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dronedet.metrics import iou  # noqa: E402
from dronedet.scoring import load_ground_truth  # noqa: E402

GREEN, RED = (64, 220, 64), (40, 40, 255)  # BGR


def draw(img, gts, preds, title):
    out = img.copy()
    for b in gts:
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), GREEN, 2)
    for x1, y1, x2, y2, s in preds:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), RED, 2)
        cv2.putText(out, f"{s:.2f}", (int(x1), max(12, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, RED, 1)
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (0, 0, 0), -1)
    cv2.putText(out, title, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--a-threshold", type=float, required=True)
    ap.add_argument("--a-name", default="model A")
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--b-threshold", type=float, required=True)
    ap.add_argument("--b-name", default="model B")
    ap.add_argument("--data", type=Path, default=Path("data/external_svanstrom"))
    ap.add_argument("--out", type=Path, default=Path("results_external/failures.jpg"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    a = {k: [p for p in v if p[4] >= args.a_threshold] for k, v in json.loads(args.a.read_text())["preds"].items()}
    b = {k: [p for p in v if p[4] >= args.b_threshold] for k, v in json.loads(args.b.read_text())["preds"].items()}
    gt = load_ground_truth(args.data / "images")
    rows = {r["file"]: r for r in csv.DictReader(open(args.data / "manifest.csv"))}
    rng = random.Random(args.seed)

    cases = []
    for cls in ("airplane", "bird", "helicopter"):
        pool = sorted(n for n, r in rows.items() if r["class"] == cls and a[n])
        cases.append((f"{cls}: false alarm", rng.choice(pool)))
    missed = sorted(
        n
        for n, r in rows.items()
        if r["role"] == "positive"
        and r["distance_bin"] == "distant"
        and not any(iou(p[:4], g) >= 0.1 for g in gt[n]["boxes"] for p in a[n])
    )
    cases.append(("distant drone: missed", rng.choice(missed)))

    tiles = []
    for label, name in cases:
        img = cv2.imread(str(args.data / "images" / name))
        boxes = gt[name]["boxes"]
        left = draw(img, boxes, a[name], f"{args.a_name} | {label} | {name}")
        right = draw(img, boxes, b[name], f"{args.b_name} | same frame")
        tiles.append(np.hstack([left, right]))
    grid = np.vstack(tiles)
    grid = cv2.resize(grid, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("saved", args.out, [n for _, n in cases])


if __name__ == "__main__":
    main()
