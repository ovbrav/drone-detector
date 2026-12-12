"""Build an external test set from the Svanström drone detection dataset.

    python scripts/prepare_external.py --raw <unzipped>/Data --out data/external_svanstrom

Source: Svanström, Englund & Alonso-Fernandez (2020), "Drone detection dataset",
Halmstad University. CC0-1.0. https://github.com/DroneDetectionThesis/Drone-detection-dataset
(Zenodo record 5500576). None of these videos are in the Seraphim training data;
scripts/check_external_leakage.py confirms it with the same dHash check as
dronedet/evaluate.py.

Only the visible-light videos (Video_V, 285 clips, 640x512) are used. Each clip
has a MATLAB groundTruth label file. Those are MATLAB objects that
scipy.io.loadmat can't open, so we read them with the `mat-io` package.

Every `--step`-th frame is kept:
- DRONE clips: frames with at least one drone box are positives. Frames where
  the drone is not labeled (out of view) are skipped.
- AIRPLANE / BIRD / HELICOPTER clips: frames where that object is labeled and
  no drone is labeled are hard negatives. Any detection there is a false alarm.

Output (YOLO layout, so both the YOLO and RF-DETR evaluations can read it):
    out/images/V_DRONE_001_f0000.jpg
    out/labels/V_DRONE_001_f0000.txt   (class 0 = drone; empty for negatives)
    out/manifest.csv                   one row per frame: clip, class, distance bin, boxes
    out/annotations_coco.json          the same drone boxes as COCO JSON
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import cv2
import numpy as np

CLASSES = ("AIRPLANE", "BIRD", "DRONE", "HELICOPTER")
CLIP_RE = re.compile(r"^V_(AIRPLANE|BIRD|DRONE|HELICOPTER)_(\d+)$")


def _boxes(value) -> np.ndarray:
    """A label cell as a (k, 4) float array. Most files store a plain k x 4
    matrix; some newer ones store a struct with a Position field."""
    value = np.asarray(value)
    if value.size == 0:
        return np.zeros((0, 4))
    if value.dtype.names and "Position" in value.dtype.names:
        parts = [_boxes(v) for v in value["Position"].ravel()]
        return np.concatenate(parts) if parts else np.zeros((0, 4))
    if value.dtype == object:
        parts = [_boxes(v) for v in value.ravel()]
        return np.concatenate(parts) if parts else np.zeros((0, 4))
    return value.astype(float).reshape(-1, 4).copy()


def read_label_rows(mat_path: Path) -> list[dict[str, np.ndarray]]:
    """Per-frame boxes from a MATLAB groundTruth file.

    Returns one dict per video frame: class name -> (k, 4) array of
    0-based [x, y, w, h] pixel boxes (k may be 0).
    """
    import matio

    gt = matio.load_from_mat(str(mat_path))["gTruth"].properties["any"]
    label_data = gt["LabelData"].flat[0]  # struct array, one row per frame
    rows = []
    for rec in label_data.ravel():
        frame = {}
        for c in CLASSES:
            if c not in label_data.dtype.names:
                frame[c] = np.zeros((0, 4))
                continue
            arr = _boxes(rec[c])
            arr[:, :2] -= 1.0  # MATLAB pixel coordinates start at 1
            frame[c] = arr
        rows.append(frame)
    return rows


def read_distance_bins(xlsx: Path) -> dict[tuple[str, int], str]:
    """(class, clip number) -> CLOSE / MEDIUM / DISTANT for the visible-light clips."""
    import openpyxl

    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    ws = wb.worksheets[0]
    bins = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        sensor, cls, num, dist = row[:4]
        if sensor == "V" and cls and num is not None:
            bins[(str(cls).strip(), int(num))] = str(dist).strip()
    return bins


def clip_box(b, w: int, h: int):
    """[x, y, w, h] -> (x1, y1, x2, y2) clipped to the image, or None if empty."""
    x1, y1 = max(0.0, b[0]), max(0.0, b[1])
    x2, y2 = min(float(w), b[0] + b[2]), min(float(h), b[1] + b[3])
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return x1, y1, x2, y2


def prepare(raw: Path, out: Path, step: int = 10, quality: int = 95) -> dict:
    video_dir = raw / "Video_V"
    bins = read_distance_bins(raw / "Video_dataset_description.xlsx")
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    manifest = []
    coco = {
        "info": {"description": f"Svanström drone detection dataset, visible-light, every {step}th frame"},
        "licenses": [{"id": 1, "name": "CC0-1.0", "url": "https://creativecommons.org/publicdomain/zero/1.0/"}],
        "categories": [{"id": 0, "name": "drone", "supercategory": "none"}],
        "images": [],
        "annotations": [],
    }
    stats = {"clips": 0, "frames_read": 0, "skipped_no_target": 0, "frame_count_mismatch": []}

    for video in sorted(video_dir.glob("V_*.mp4")):
        m = CLIP_RE.match(video.stem)
        if not m:
            continue
        cls, num = m.group(1), int(m.group(2))
        rows = read_label_rows(video_dir / f"{video.stem}_LABELS.mat")
        cap = cv2.VideoCapture(str(video))
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n_video != len(rows):
            stats["frame_count_mismatch"].append((video.stem, n_video, len(rows)))
        stats["clips"] += 1
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or idx >= len(rows):
                break
            if idx % step == 0:
                stats["frames_read"] += 1
                h, w = frame.shape[:2]
                boxes = {c: [b for b in (clip_box(x, w, h) for x in rows[idx][c]) if b] for c in CLASSES}
                drones = boxes["DRONE"]
                if cls == "DRONE":
                    keep, role = bool(drones), "positive"
                else:
                    keep, role = bool(boxes[cls]) and not drones, "hard_negative"
                if not keep:
                    stats["skipped_no_target"] += 1
                else:
                    name = f"{video.stem}_f{idx:04d}"
                    cv2.imwrite(str(out / "images" / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                    lines = [
                        f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
                        for x1, y1, x2, y2 in drones
                    ]
                    (out / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                    image_id = len(coco["images"])
                    coco["images"].append({"id": image_id, "file_name": f"{name}.jpg", "width": w, "height": h})
                    for x1, y1, x2, y2 in drones:
                        coco["annotations"].append(
                            {
                                "id": len(coco["annotations"]),
                                "image_id": image_id,
                                "category_id": 0,
                                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                                "area": round((x2 - x1) * (y2 - y1), 2),
                                "iscrowd": 0,
                            }
                        )
                    manifest.append(
                        {
                            "file": f"{name}.jpg",
                            "clip": video.stem,
                            "class": cls.lower(),
                            "role": role,
                            "distance_bin": bins.get((cls, num), "UNKNOWN").lower(),
                            "frame": idx,
                            "drone_boxes": len(drones),
                            "other_boxes": sum(len(boxes[c]) for c in CLASSES if c != "DRONE"),
                        }
                    )
            idx += 1
        cap.release()

    with open(out / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    (out / "annotations_coco.json").write_text(json.dumps(coco))

    counts: dict = {}
    for r in manifest:
        key = f"{r['class']}/{r['distance_bin']}"
        counts[key] = counts.get(key, 0) + 1
    stats.update(
        {
            "images": len(manifest),
            "positives": sum(r["role"] == "positive" for r in manifest),
            "hard_negatives": sum(r["role"] == "hard_negative" for r in manifest),
            "drone_boxes": len(coco["annotations"]),
            "by_class_and_distance": dict(sorted(counts.items())),
        }
    )
    (out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    return stats


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True, help="the dataset's Data/ folder")
    ap.add_argument("--out", type=Path, default=Path("data/external_svanstrom"))
    ap.add_argument("--step", type=int, default=10, help="keep every Nth frame")
    args = ap.parse_args(argv)
    print(json.dumps(prepare(args.raw, args.out, args.step), indent=2))


if __name__ == "__main__":
    main()
