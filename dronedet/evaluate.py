"""Score the trained model on the held-out test images, honestly.

    python -m dronedet.evaluate

Writes results/metrics.json, results/metrics.md and a gallery of hits,
misses and false alarms in results/examples/.

What it measures:
1. Standard YOLO metrics (mAP50, mAP50-95) from Ultralytics.
2. Precision / recall at the confidence thresholds a user can pick in the app.
3. Recall split by drone size (small drones far away are the hard case).
4. The same scores again on only the test images that are NOT near-copies of
   a training image, to check the score isn't inflated by video frames that
   leaked across the split.
5. False alarms on drone-free photos of birds, planes and kites (COCO),
   if data/negatives exists (build it with `python -m dronedet.negatives`).
6. Speed on CPU, which is what the free Hugging Face Space runs on.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

from .dedup import hash_files, near_duplicates
from .detect import GT_COLOR, annotate, load_model
from .metrics import Score, match_image, score_at_thresholds, yolo_label_to_boxes

THRESHOLDS = (0.1, 0.25, 0.4, 0.5, 0.6, 0.75)
APP_THRESHOLD = 0.25


def read_yaml_paths(data_yaml: Path) -> dict:
    """Tiny reader for the data.yaml we write (avoids a PyYAML dependency)."""
    values = {}
    for line in data_yaml.read_text().splitlines():
        if ":" in line and not line.startswith(" "):
            key, val = line.split(":", 1)
            values[key.strip()] = val.strip()
    root = Path(values["path"])
    return {k: root / values[k] for k in ("train", "val", "test") if values.get(k)}


def label_for(img: Path) -> Path:
    # YOLO convention: .../images/x.jpg -> .../labels/x.txt
    return img.parent.parent / "labels" / (img.stem + ".txt")


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def collect_predictions(model, images, imgsz: int, floor: float = 0.05, device: str | None = None):
    """Yield (path, image_rgb_shape, preds, gts) for every test image."""
    for path in images:
        img = cv2.imread(str(path))
        h, w = img.shape[:2]
        res = model.predict(img, conf=floor, imgsz=imgsz, verbose=False, device=device)[0]
        boxes = zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), strict=True)
        preds = [(tuple(b), float(s)) for b, s in boxes]
        lbl = label_for(path)
        gts = yolo_label_to_boxes(lbl.read_text(), w, h) if lbl.exists() else []
        yield path, preds, gts


def cpu_speed(weights: Path, images, imgsz: int, n: int = 50) -> float:
    """Median milliseconds per image on CPU."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    sample = images[:n]
    model.predict(cv2.imread(str(sample[0])), imgsz=imgsz, device="cpu", verbose=False)  # warm-up
    times = []
    for p in sample:
        img = cv2.imread(str(p))
        t = time.perf_counter()
        model.predict(img, imgsz=imgsz, device="cpu", verbose=False)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def save_gallery(records, out_dir: Path, threshold: float, per_kind: int = 6, seed: int = 0) -> dict:
    """Save example images: green = real drone (label), red = model's box."""
    rng = random.Random(seed)
    kinds = {"hits": [], "misses": [], "false_alarms": []}
    for path, preds, gts in records:
        kept = [p for p in preds if p[1] >= threshold]
        tp, fp, matched = match_image(kept, gts)
        if gts and all(matched):
            kinds["hits"].append((path, kept, gts))
        if gts and not all(matched):
            kinds["misses"].append((path, kept, gts))
        if fp:
            kinds["false_alarms"].append((path, kept, gts))
    saved = {}
    for kind, items in kinds.items():
        folder = out_dir / kind
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.jpg"):
            old.unlink()
        picks = rng.sample(items, min(per_kind, len(items)))
        for i, (path, kept, gts) in enumerate(picks):
            img = cv2.imread(str(path))[:, :, ::-1]
            img = annotate(img, [{"box": g} for g in gts], color=GT_COLOR, label="label")
            img = annotate(img, [{"box": b, "score": s} for b, s in kept])
            cv2.imwrite(str(folder / f"{i}_{path.stem[:40]}.jpg"), img[:, :, ::-1])
        saved[kind] = len(items)
    return saved


def score_negatives(model, folder: Path, imgsz: int, device: str | None, out_dir: Path, per_kind: int = 6):
    """Every box on a drone-free image is a false alarm. Returns per-threshold
    and per-category false-alarm rates, and saves a credited gallery."""
    from .negatives import REDISTRIBUTABLE, read_manifest

    manifest = read_manifest(folder) if (folder / "manifest.csv").exists() else {}
    images = list_images(folder / "images")
    records = [(p, preds) for p, preds, _ in collect_predictions(model, images, imgsz, device=device)]

    def rate(rows, t):
        return sum(any(s >= t for _, s in preds) for _, preds in rows) / len(rows) if rows else None

    result = {
        "images": len(records),
        "false_alarm_rate": {str(t): round(rate(records, t), 4) for t in THRESHOLDS},
        "false_boxes_at_app_threshold": sum(sum(s >= APP_THRESHOLD for _, s in preds) for _, preds in records),
        "by_category": {},
    }
    cats = sorted({r["category"] for r in manifest.values()})
    for c in cats:
        rows = [r for r in records if manifest.get(r[0].stem, {}).get("category") == c]
        result["by_category"][c] = {
            "images": len(rows),
            "false_alarm_rate": round(rate(rows, APP_THRESHOLD), 4),
        }

    # Gallery: worst false alarms, only from photos whose licence allows sharing.
    folder_out = out_dir / "negatives"
    folder_out.mkdir(parents=True, exist_ok=True)
    for old in folder_out.glob("*"):
        old.unlink()
    shareable = [
        (p, [(b, s) for b, s in preds if s >= APP_THRESHOLD])
        for p, preds in records
        if str(manifest.get(p.stem, {}).get("license")) in {str(k) for k in REDISTRIBUTABLE}
    ]
    shareable = sorted((r for r in shareable if r[1]), key=lambda r: -max(s for _, s in r[1]))[:per_kind]
    credits = ["# Photo credits", "", "From COCO 2017 (cocodataset.org). Original Flickr photos:", ""]
    for i, (path, kept) in enumerate(shareable):
        img = cv2.imread(str(path))[:, :, ::-1]
        img = annotate(img, [{"box": b, "score": s} for b, s in kept])
        name = f"{i}_{manifest[path.stem]['category']}.jpg"
        cv2.imwrite(str(folder_out / name), img[:, :, ::-1])
        row = manifest[path.stem]
        credits.append(f"- {name}: {row['flickr_url']} ({REDISTRIBUTABLE[int(row['license'])]})")
    (folder_out / "CREDITS.md").write_text("\n".join(credits) + "\n")
    return result


def fmt(x) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def to_markdown(m: dict) -> str:
    app = m["at_threshold"][str(APP_THRESHOLD)]
    lines = [
        "# Evaluation results",
        "",
        f"Model `{m['weights']}` on {m['test_images']} held-out test images "
        f"({app['drones']} labeled drones). Image size {m['imgsz']}.",
        "",
        "## Headline (confidence 0.25, the app's default)",
        "",
        "| Metric | Value | Plain English |",
        "|---|---|---|",
        f"| Precision | {fmt(app['precision'])} | Of the boxes it draws, this share are real drones |",
        f"| Recall | {fmt(app['recall'])} | Of the real drones, this share get found |",
        f"| mAP50 | {fmt(m['ultralytics']['mAP50'])} | Benchmark score averaged over all thresholds |",
        f"| mAP50-95 | {fmt(m['ultralytics']['mAP50-95'])} | Same, but also rewards tight boxes |",
        f"| CPU speed | {m['cpu_ms_per_image']:.0f} ms/image | One image on a laptop-class CPU |",
        "",
        "## Precision vs recall at each threshold",
        "",
        "| Threshold | Precision | Recall | F1 | False boxes | Missed drones |",
        "|---|---|---|---|---|---|",
    ]
    for t, s in m["at_threshold"].items():
        lines.append(
            f"| {t} | {fmt(s['precision'])} | {fmt(s['recall'])} | {fmt(s['f1'])} "
            f"| {s['false_positives']} | {s['missed']} |"
        )
    sz = app["recall_by_size"]
    n = app["drones_by_size"]
    lines += [
        "",
        "## Recall by drone size (confidence 0.25)",
        "",
        "| Size | Drones | Recall |",
        "|---|---|---|",
        f"| Small (under 32x32 px) | {n['small']} | {fmt(sz['small'])} |",
        f"| Medium | {n['medium']} | {fmt(sz['medium'])} |",
        f"| Large (over 96x96 px) | {n['large']} | {fmt(sz['large'])} |",
    ]
    d = m["leakage_check"]
    clean = d["clean_at_app_threshold"]
    lines += [
        "",
        "## Leakage check",
        "",
        f"{d['near_duplicate_test_images']} of {m['test_images']} test images "
        f"({d['near_duplicate_share']:.1%}) look almost identical to a training image "
        f"(dHash distance <= {d['max_distance']}). On the {clean['images']} test images "
        f"with no near-copy in training: precision {fmt(clean['precision'])}, "
        f"recall {fmt(clean['recall'])}.",
    ]
    neg = m.get("negatives")
    if neg:
        lines += [
            "",
            "## False alarms on drone-free photos (birds, planes, kites)",
            "",
            f"{neg['images']} COCO photos with no drone. False-alarm rate = share of photos where the "
            "model drew at least one box.",
            "",
            "| Threshold | False-alarm rate |",
            "|---|---|",
        ]
        lines += [f"| {t} | {fmt(r)} |" for t, r in neg["false_alarm_rate"].items()]
        lines += ["", "| Category (at 0.25) | Photos | False-alarm rate |", "|---|---|---|"]
        lines += [f"| {c} | {v['images']} | {fmt(v['false_alarm_rate'])} |" for c, v in neg["by_category"].items()]
    if app["empty_images"]:
        lines += [
            "",
            "## False alarms on drone-free images",
            "",
            f"{app['false_alarm_images']} of {app['empty_images']} test images with no drone "
            f"got at least one box ({app['false_alarm_images'] / app['empty_images']:.1%}).",
        ]
    return "\n".join(lines) + "\n"


def evaluate(
    weights: Path,
    data: Path = Path("data/subset/data.yaml"),
    imgsz: int = 640,
    out: Path = Path("results"),
    device: str | None = None,
    max_distance: int = 4,
    limit: int | None = None,
    negatives: Path | None = Path("data/negatives"),
) -> dict:
    from .train import pick_device

    device = device or pick_device()
    paths = read_yaml_paths(data)
    test_images = list_images(paths["test"])
    if limit:
        test_images = test_images[:limit]

    model = load_model(str(weights))
    val = model.val(
        data=str(data),
        split="test",
        imgsz=imgsz,
        device=device,
        plots=True,
        project=str(out),
        name="ultralytics",
        exist_ok=True,
        verbose=False,
    )
    ultra = {
        "precision": round(float(val.box.mp), 4),
        "recall": round(float(val.box.mr), 4),
        "mAP50": round(float(val.box.map50), 4),
        "mAP50-95": round(float(val.box.map), 4),
    }

    records = list(collect_predictions(model, test_images, imgsz, device=device))
    scores = score_at_thresholds([(p, g) for _, p, g in records], THRESHOLDS)

    train_hashes = hash_files(list_images(paths["train"]))
    test_hashes = hash_files([r[0] for r in records])
    dup = near_duplicates(test_hashes, train_hashes, max_distance=max_distance)
    clean = Score()
    for (_path, preds, gts), is_dup in zip(records, dup, strict=True):
        if not is_dup:
            clean.add([p for p in preds if p[1] >= APP_THRESHOLD], gts)

    out.mkdir(parents=True, exist_ok=True)
    gallery = save_gallery(records, out / "examples", APP_THRESHOLD)
    best_t = max(scores, key=lambda t: scores[t].f1)

    metrics = {
        "weights": str(weights),
        "imgsz": imgsz,
        "test_images": len(records),
        "ultralytics": ultra,
        "at_threshold": {str(t): s.as_dict() for t, s in scores.items()},
        "best_f1_threshold": best_t,
        "leakage_check": {
            "max_distance": max_distance,
            "near_duplicate_test_images": int(dup.sum()),
            "near_duplicate_share": round(float(dup.mean()) if len(dup) else 0.0, 4),
            "clean_at_app_threshold": clean.as_dict(),
        },
        "negatives": (
            score_negatives(model, negatives, imgsz, device, out / "examples")
            if negatives and (negatives / "images").is_dir()
            else None
        ),
        "cpu_ms_per_image": round(cpu_speed(weights, test_images, imgsz), 1),
        "gallery_counts": gallery,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (out / "metrics.md").write_text(to_markdown(metrics))
    print(to_markdown(metrics))
    return metrics


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=Path("models/drone-yolo26n.pt"))
    ap.add_argument("--data", type=Path, default=Path("data/subset/data.yaml"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-distance", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="only the first N test images (quick check)")
    ap.add_argument("--negatives", type=Path, default=Path("data/negatives"), help="drone-free test photos")
    args = ap.parse_args(argv)
    evaluate(
        args.weights,
        args.data,
        args.imgsz,
        args.out,
        args.device,
        args.max_distance,
        args.limit,
        args.negatives,
    )


if __name__ == "__main__":
    main()
