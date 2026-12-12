"""Pick a model's operating confidence on the validation set (never on test).

    python scripts/pick_threshold.py --preds results_rfdetr/preds/seraphim_val.json

Rule: the confidence with the best F1 (precision/recall balance, IoU >= 0.5)
on the Seraphim validation images, which include 210 drone-free photos, on a
0.05 grid. For reference, v3's shipped 0.25 is the Ultralytics default, not
tuned; on this rule v3's best is 0.30 (val F1 0.942 vs 0.938 at 0.25), so the
shipped setting is close to what the rule would pick.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dronedet.metrics import score_at_thresholds  # noqa: E402
from dronedet.scoring import load_ground_truth, load_preds  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", type=Path, required=True)
    ap.add_argument("--images", type=Path, default=Path("data/subset_v2/val/images"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    preds = load_preds(args.preds)["preds"]
    gt = load_ground_truth(args.images)
    grid = [round(0.05 * i, 2) for i in range(1, 20)]
    pairs = [([(tuple(p[:4]), p[4]) for p in preds[n]], gt[n]["boxes"]) for n in gt]
    scores = score_at_thresholds(pairs, grid)
    table = {
        str(t): {
            "f1": round(s.f1, 4),
            "precision": round(s.precision, 4),
            "recall": round(s.recall, 4),
            "false_alarm_images": f"{s.false_alarm_images}/{s.empty_images}",
        }
        for t, s in scores.items()
    }
    best = max(grid, key=lambda t: (round(scores[t].f1, 4), -t))
    result = {"rule": "max F1 on Seraphim val, 0.05 grid", "threshold": best, "table": table}
    for t, row in table.items():
        print(t, row, "<-- picked" if float(t) == best else "")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
