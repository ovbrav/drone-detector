"""Plain-Python scoring for object detection.

Ultralytics already reports mAP, but mAP averages over every confidence
threshold. A person using the demo sees one threshold (the slider), so this
module scores the detector the way a user experiences it: at a fixed
confidence, how many real drones did it find (recall), and how many of its
boxes were real drones (precision)?

Boxes are (x1, y1, x2, y2) in pixels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# COCO's size buckets, measured in box area (pixels^2) at the evaluated size.
SMALL_MAX = 32 * 32
MEDIUM_MAX = 96 * 96
SIZE_BUCKETS = ("small", "medium", "large")


def iou(a, b) -> float:
    """Intersection-over-union of two boxes: 1.0 is a perfect overlap, 0.0 is none."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0.0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)


def size_bucket(box) -> str:
    """COCO-style size bucket for a box: small (<32x32), medium (<96x96) or large."""
    area = (box[2] - box[0]) * (box[3] - box[1])
    if area < SMALL_MAX:
        return "small"
    if area < MEDIUM_MAX:
        return "medium"
    return "large"


def match_image(preds, gts, iou_thr: float = 0.5):
    """Greedily match predicted boxes to ground-truth boxes for one image.

    preds: list of (box, score). gts: list of boxes.
    Highest-confidence predictions claim a ground truth first, and each
    ground truth can be claimed once (the standard COCO/VOC rule).

    Returns (tp, fp, matched) where matched[i] says whether gts[i] was found.
    """
    matched = [False] * len(gts)
    tp = fp = 0
    for box, _score in sorted(preds, key=lambda p: -p[1]):
        best, best_j = iou_thr, -1
        for j, gt in enumerate(gts):
            if matched[j]:
                continue
            overlap = iou(box, gt)
            if overlap >= best:
                best, best_j = overlap, j
        if best_j >= 0:
            matched[best_j] = True
            tp += 1
        else:
            fp += 1
    return tp, fp, matched


@dataclass
class Score:
    """Running totals for one confidence threshold."""

    tp: int = 0
    fp: int = 0
    fn: int = 0
    images: int = 0
    empty_images: int = 0  # images with no drone at all
    false_alarm_images: int = 0  # empty images where the model still drew a box
    gt_by_size: dict = field(default_factory=lambda: dict.fromkeys(SIZE_BUCKETS, 0))
    found_by_size: dict = field(default_factory=lambda: dict.fromkeys(SIZE_BUCKETS, 0))

    def add(self, preds, gts, iou_thr: float = 0.5) -> None:
        tp, fp, matched = match_image(preds, gts, iou_thr)
        self.tp += tp
        self.fp += fp
        self.fn += len(gts) - tp
        self.images += 1
        if not gts:
            self.empty_images += 1
            if preds:
                self.false_alarm_images += 1
        for gt, hit in zip(gts, matched, strict=True):
            bucket = size_bucket(gt)
            self.gt_by_size[bucket] += 1
            self.found_by_size[bucket] += int(hit)

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def as_dict(self) -> dict:
        return {
            "images": self.images,
            "drones": self.tp + self.fn,
            "true_positives": self.tp,
            "false_positives": self.fp,
            "missed": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "empty_images": self.empty_images,
            "false_alarm_images": self.false_alarm_images,
            "recall_by_size": {
                b: (round(self.found_by_size[b] / n, 4) if (n := self.gt_by_size[b]) else None)
                for b in SIZE_BUCKETS
            },
            "drones_by_size": dict(self.gt_by_size),
        }


def score_at_thresholds(records, thresholds, iou_thr: float = 0.5) -> dict:
    """Score many thresholds from one prediction pass.

    records: iterable of (preds, gts) per image, where preds were made with a
    low confidence floor so higher thresholds can be applied afterwards.
    """
    scores = {t: Score() for t in thresholds}
    for preds, gts in records:
        for t, s in scores.items():
            s.add([p for p in preds if p[1] >= t], gts, iou_thr)
    return scores


def yolo_label_to_boxes(text: str, width: int, height: int):
    """Parse a YOLO label file (class cx cy w h, all 0-1) into pixel boxes."""
    boxes = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, w, h = (float(v) for v in parts[1:5])
        boxes.append(
            (
                (cx - w / 2) * width,
                (cy - h / 2) * height,
                (cx + w / 2) * width,
                (cy + h / 2) * height,
            )
        )
    return boxes
