"""Convert the v2/v3 training data to the COCO layout RF-DETR reads.

    python -m dronedet.rfdetr_data --src data/subset_v2 --out data/rfdetr_v2

RF-DETR is trained on exactly the images v3 was trained on: the 20,000 Seraphim
train images plus 1,890 drone-free COCO photos (data/negatives_train), and
validated on the same 2,000 + 210. Drone-free photos become images with no
annotations, which RF-DETR treats as background, the same role empty YOLO
label files play for v3. The Seraphim test split is not copied: it is only
used for the final evaluation (scripts/score_predictions.py).

Layout written (images are symlinks, nothing is copied):
    out/train/_annotations.coco.json + images
    out/valid/_annotations.coco.json + images

No Ultralytics code is used.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from PIL import Image

from .metrics import yolo_label_to_boxes

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = {"train": "train", "val": "valid"}


def convert_split(src: Path, dst: Path) -> dict:
    """src has images/ and labels/ (YOLO). Writes dst/_annotations.coco.json and image symlinks."""
    dst.mkdir(parents=True, exist_ok=True)
    coco = {
        "info": {"description": f"converted from {src}"},
        "categories": [{"id": 0, "name": "drone", "supercategory": "none"}],
        "images": [],
        "annotations": [],
    }
    background = 0
    for img_path in sorted((src / "images").iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        with Image.open(img_path) as img:
            w, h = img.size
        image_id = len(coco["images"])
        coco["images"].append({"id": image_id, "file_name": img_path.name, "width": w, "height": h})
        link = dst / img_path.name
        if not link.exists():
            os.symlink(img_path.resolve(), link)
        label = src / "labels" / (img_path.stem + ".txt")
        boxes = yolo_label_to_boxes(label.read_text(), w, h) if label.exists() else []
        if not boxes:
            background += 1
        for x1, y1, x2, y2 in boxes:
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(w), x2), min(float(h), y2)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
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
    (dst / "_annotations.coco.json").write_text(json.dumps(coco))
    return {"images": len(coco["images"]), "boxes": len(coco["annotations"]), "background_images": background}


def convert(src: Path, out: Path) -> dict:
    return {name: convert_split(src / s, out / name) for s, name in SPLITS.items()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("data/subset_v2"))
    ap.add_argument("--out", type=Path, default=Path("data/rfdetr_v2"))
    args = ap.parse_args(argv)
    stats = convert(args.src, args.out)
    (args.out / "stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
