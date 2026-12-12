"""Model-agnostic scoring of saved detections.

Both detectors (YOLO v3 and RF-DETR) write their raw boxes to the same JSON
format (see scripts/predict_yolo.py and dronedet/rfdetr_detect.py). This module
scores those files with one code path, so the comparison is like for like:

- mAP50 and mAP50-95 from pycocotools (the COCO reference implementation),
- precision / recall / recall by size at fixed confidence thresholds
  (dronedet.metrics, the same rules as dronedet/evaluate.py),
- false-alarm rate = share of drone-free images with at least one box,
  overall and per group (COCO category, or external clip class),
- recall by group (the external set's distance bins).

No Ultralytics code is imported here.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
from pathlib import Path

from PIL import Image

from .metrics import Score, score_at_thresholds, yolo_label_to_boxes

THRESHOLDS = (0.1, 0.25, 0.4, 0.5, 0.6, 0.75)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_ground_truth(images_dir: Path) -> dict[str, dict]:
    """file name -> {"size": (w, h), "boxes": [(x1, y1, x2, y2), ...]} from YOLO labels."""
    labels_dir = images_dir.parent / "labels"
    out = {}
    for p in sorted(images_dir.iterdir()):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        with Image.open(p) as img:
            w, h = img.size
        lbl = labels_dir / (p.stem + ".txt")
        boxes = yolo_label_to_boxes(lbl.read_text(), w, h) if lbl.exists() else []
        out[p.name] = {"size": (w, h), "boxes": boxes}
    return out


def read_groups(images_dir: Path, column: str) -> dict[str, str]:
    """file stem/name -> group, from a manifest.csv next to images/ (if any)."""
    manifest = images_dir.parent / "manifest.csv"
    if not manifest.exists():
        return {}
    groups = {}
    with open(manifest, newline="") as f:
        for row in csv.DictReader(f):
            key = row.get("file") or row.get("id") or row.get("stem")
            if key is None or column not in row:
                continue
            groups[Path(key).stem] = row[column]
    return groups


def coco_map(gt: dict[str, dict], preds: dict[str, list], loose_iou: float | None = None) -> dict:
    """mAP50 and mAP50-95 over the given images with pycocotools (and AP at
    loose_iou, if given)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    names = sorted(gt)
    images, anns, dets = [], [], []
    for i, name in enumerate(names):
        w, h = gt[name]["size"]
        images.append({"id": i, "file_name": name, "width": w, "height": h})
        for x1, y1, x2, y2 in gt[name]["boxes"]:
            bw, bh = x2 - x1, y2 - y1
            anns.append(
                {
                    "id": len(anns) + 1,
                    "image_id": i,
                    "category_id": 1,
                    "bbox": [x1, y1, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                }
            )
        for x1, y1, x2, y2, s in preds.get(name, []):
            dets.append({"image_id": i, "category_id": 1, "bbox": [x1, y1, x2 - x1, y2 - y1], "score": s})
    if not anns or not dets:
        return {"mAP50": 0.0, "mAP50-95": 0.0}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "drone"}]}
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        out = {"mAP50": round(float(ev.stats[1]), 4), "mAP50-95": round(float(ev.stats[0]), 4)}
        if loose_iou is not None:
            import numpy as np

            ev = COCOeval(coco_gt, coco_dt, "bbox")
            ev.params.iouThrs = np.array([loose_iou])
            ev.evaluate()
            ev.accumulate()
            prec = ev.eval["precision"][0, :, 0, 0, -1]  # IoU, recall, class, area=all, maxDets=100
            out[f"AP{int(loose_iou * 100)}"] = round(float(prec[prec > -1].mean()), 4) if (prec > -1).any() else 0.0
    return out


def false_alarm_rate(names, preds, t: float):
    rows = [any(p[4] >= t for p in preds.get(n, [])) for n in names]
    return round(sum(rows) / len(rows), 4) if rows else None


def score(
    preds: dict[str, list],
    gt: dict[str, dict],
    threshold: float,
    groups: dict[str, str] | None = None,
    map_on: str = "all",
    fa_groups: dict[str, str] | None = None,
    loose_iou: float | None = None,
) -> dict:
    """Score one model on one image set.

    groups: file stem -> group, for recall by group (drone images).
    fa_groups: file stem -> group, for false alarms by group (drone-free
    images); defaults to groups.
    loose_iou: also report AP, precision/recall and recall by group with this
    lower IoU bar (for labels drawn looser than the model's boxes).
    map_on: "all" scores mAP over every image (empty images add false
    positives, as Ultralytics does); "positives" only over images with a drone.
    """
    groups = groups or {}
    fa_groups = groups if fa_groups is None else fa_groups
    thresholds = sorted(set(THRESHOLDS) | {threshold})
    positives = [n for n in gt if gt[n]["boxes"]]
    negatives = [n for n in gt if not gt[n]["boxes"]]

    def as_pairs(names):
        return [([(tuple(p[:4]), p[4]) for p in preds.get(n, [])], gt[n]["boxes"]) for n in names]

    result: dict = {"images": len(gt), "images_with_drones": len(positives), "drone_free_images": len(negatives)}
    if positives:
        names = list(gt) if map_on == "all" else positives
        result["map_over"] = map_on
        result.update(coco_map({n: gt[n] for n in names}, preds, loose_iou))
        scores = score_at_thresholds(as_pairs(names), thresholds)
        result["at_threshold"] = {str(t): s.as_dict() for t, s in scores.items()}
        if loose_iou is not None:
            loose = score_at_thresholds(as_pairs(names), [threshold], iou_thr=loose_iou)[threshold]
            result[f"at_threshold_iou{loose_iou}"] = loose.as_dict()
        # Recall per group (e.g. distance bin) at the chosen threshold.
        for key, bar in (("recall_by_group", 0.5), (f"recall_by_group_iou{loose_iou}", loose_iou)):
            if bar is None:
                continue
            by = {}
            for n in positives:
                g = groups.get(Path(n).stem)
                if g is None:
                    continue
                kept = [(tuple(p[:4]), p[4]) for p in preds.get(n, []) if p[4] >= threshold]
                by.setdefault(g, Score()).add(kept, gt[n]["boxes"], iou_thr=bar)
            if by:
                result[key] = {g: {"drones": s.tp + s.fn, "recall": round(s.recall, 4)} for g, s in sorted(by.items())}
    if negatives:
        result["false_alarm_rate"] = {str(t): false_alarm_rate(negatives, preds, t) for t in thresholds}
        by_group: dict[str, list] = {}
        for n in negatives:
            g = fa_groups.get(Path(n).stem)
            if g is not None:
                by_group.setdefault(g, []).append(n)
        if by_group:
            result["false_alarm_by_group"] = {
                g: {"images": len(ns), "false_alarm_rate": false_alarm_rate(ns, preds, threshold)}
                for g, ns in sorted(by_group.items())
            }
    result["threshold"] = threshold
    return result


def load_preds(path: Path) -> dict:
    return json.loads(Path(path).read_text())
