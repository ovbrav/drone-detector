"""Build a drone-free "hard negative" test set: birds, planes and kites.

The Seraphim dataset has a drone in every image, so it can't tell us how often
the model raises a false alarm. These photos come from COCO 2017, a public
dataset of everyday scenes. None of them contain a drone, but many contain
things in the sky that look like one. Any box the model draws on them is a
false alarm.

    python -m dronedet.negatives          # ~250 MB of labels + ~1,000 photos

Used only for testing, never for training.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import urllib.request
import zipfile
from pathlib import Path

ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMAGE_URL = "http://images.cocodataset.org/{split}/{file}"
# COCO category ids
CATEGORIES = {16: "bird", 5: "airplane", 38: "kite"}
# COCO licence ids that allow redistribution with credit (no NonCommercial/NoDerivs).
REDISTRIBUTABLE = {4: "CC BY 2.0", 5: "CC BY-SA 2.0", 7: "No known copyright", 8: "US Government work"}


def select(annotation_files: dict[str, dict], per_category: int = 350, seed: int = 0) -> list[dict]:
    """Pick up to per_category images for each sky category.

    annotation_files maps a COCO split name (e.g. "val2017") to its parsed
    instances JSON. Each image is assigned to one category (the first of
    bird, airplane, kite it contains), so no image is counted twice.
    """
    by_cat: dict[str, list[dict]] = {name: [] for name in CATEGORIES.values()}
    seen = set()
    for split, ann in sorted(annotation_files.items()):
        images = {img["id"]: img for img in ann["images"]}
        cats_per_image: dict[int, set] = {}
        for a in ann["annotations"]:
            if a["category_id"] in CATEGORIES:
                cats_per_image.setdefault(a["image_id"], set()).add(a["category_id"])
        for image_id, cats in sorted(cats_per_image.items()):
            img = images[image_id]
            if img["file_name"] in seen:
                continue
            seen.add(img["file_name"])
            category = CATEGORIES[next(c for c in CATEGORIES if c in cats)]
            by_cat[category].append(
                {
                    "file": img["file_name"],
                    "split": split,
                    "category": category,
                    "license": img.get("license"),
                    "flickr_url": img.get("flickr_url", ""),
                }
            )
    rng = random.Random(seed)
    picked = []
    for category in CATEGORIES.values():
        pool = by_cat[category]
        picked += rng.sample(pool, min(per_category, len(pool)))
    return sorted(picked, key=lambda r: r["file"])


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def build(out: Path = Path("data/negatives"), per_category: int = 350, seed: int = 0) -> dict:
    zpath = _download(ANNOTATIONS_URL, out / "_coco" / "annotations_trainval2017.zip")
    annotations = {}
    with zipfile.ZipFile(zpath) as zf:
        for split in ("train2017", "val2017"):
            with zf.open(f"annotations/instances_{split}.json") as f:
                annotations[split] = json.load(f)
    picked = select(annotations, per_category, seed)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(picked, 1):
        _download(IMAGE_URL.format(**row), out / "images" / row["file"])
        (out / "labels" / (Path(row["file"]).stem + ".txt")).write_text("")
        if i % 100 == 0:
            print(f"  {i}/{len(picked)} images")
    with open(out / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "split", "category", "license", "flickr_url"])
        writer.writeheader()
        writer.writerows(picked)
    counts = {c: sum(r["category"] == c for r in picked) for c in CATEGORIES.values()}
    print(f"negatives: {len(picked)} images {counts} -> {out}")
    return counts


def read_manifest(folder: Path) -> dict[str, dict]:
    """file stem -> manifest row."""
    with open(folder / "manifest.csv", newline="") as f:
        return {Path(r["file"]).stem: r for r in csv.DictReader(f)}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/negatives"))
    ap.add_argument("--per-category", type=int, default=350)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    build(args.out, args.per_category, args.seed)


if __name__ == "__main__":
    main()
