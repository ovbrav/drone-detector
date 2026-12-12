"""Score saved detections on the three test sets with one code path.

    python scripts/score_predictions.py --name yolo_v3 --threshold 0.25 \
        --external results_external/preds/yolo_v3_external.json \
        --seraphim-test results_external/preds/yolo_v3_seraphim_test.json \
        --coco-neg results_external/preds/yolo_v3_coco_neg.json \
        --out results_external/yolo_v3.json

Any of the three prediction files may be left out. See dronedet/scoring.py for
what is measured.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dronedet.scoring import load_ground_truth, load_preds, read_groups, score  # noqa: E402

SETS = {
    # name: (images folder, mAP over, recall group column, false-alarm group column, loose IoU)
    # The external set's boxes are drawn with a margin around the drone (see data/EXTERNAL.md),
    # so it also gets scores at IoU >= 0.1 ("found the drone") next to the standard IoU >= 0.5.
    "seraphim_test": (Path("data/subset_v2/test/images"), "all", None, None, None),
    "seraphim_val": (Path("data/subset_v2/val/images"), "all", None, None, None),
    "coco_neg": (Path("data/negatives/images"), "all", None, "category", None),
    "external": (Path("data/external_svanstrom/images"), "positives", "distance_bin", "class", 0.1),
}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--threshold", type=float, required=True, help="the model's operating confidence")
    for s in SETS:
        ap.add_argument(f"--{s.replace('_', '-')}", type=Path, default=None, help=f"predictions on {s}")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    report = {"name": args.name, "threshold": args.threshold, "sets": {}}
    for s, (images, map_on, rcol, fcol, loose) in SETS.items():
        path = getattr(args, s)
        if path is None:
            continue
        p = load_preds(path)
        gt = load_ground_truth(images)
        missing = [n for n in gt if n not in p["preds"]]
        if missing:
            raise SystemExit(f"{path}: no predictions for {len(missing)} images in {images}")
        groups = read_groups(images, rcol) if rcol else {}
        fa_groups = read_groups(images, fcol) if fcol else {}
        r = score(p["preds"], gt, args.threshold, groups=groups, map_on=map_on, fa_groups=fa_groups, loose_iou=loose)
        r["model"] = p.get("model")
        r["imgsz"] = p.get("imgsz")
        report["sets"][s] = r
        print(s, json.dumps({k: r.get(k) for k in ("mAP50", "mAP50-95")}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
