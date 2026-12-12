"""Check that no external test frame is a near-copy of a training image.

    python scripts/check_external_leakage.py --external data/external_svanstrom \
        --train data/subset_v2/train/images data/subset_v2/val/images data/raw/train/images

Same dHash test as dronedet/evaluate.py (distance <= 4 of 64 bits). Seraphim
images were resized and padded to 640x640, so each external frame (640x512) is
also hashed after padding it to a square with black and with grey (114) bars,
the two usual pad colours.

Stage 1 is the repo's usual 64-bit test: a frame is a candidate if any of its
three fingerprints is within --max-distance bits of a training image. On this
set that test is not enough: most frames are smooth sky, and a 9x8 thumbnail
of smooth sky looks like thousands of other sky photos (even Seraphim *test*
images that were never trained on match). A finer 256-bit dHash has the same
problem, because the bits of a smooth gradient all point the same way.

So stage 2 compares what is *in* the picture rather than the sky colour: both
images are shrunk to 128x128 grey, the smooth background is removed (image
minus a heavy blur), and the two residuals are correlated. A resized, padded,
re-encoded copy of a frame scores about 0.9-1.0; two different sky photos score
near 0. Pairs at or above --min-correlation (0.6) are reported as
near-duplicates. A self-test runs first: it checks that a padded, resized,
JPEG-recompressed copy of external frames is caught, and that the next sampled
frame of the same clip (10 frames later) usually is too, so the check is known
to be able to fire. --pairs-image draws a sample of each stage's pairs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dronedet.dedup import hash_files, near_duplicates  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def dhash_image(img: Image.Image, size: int = 8) -> int:
    small = img.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    px = np.asarray(small, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def pad_square(img: Image.Image, fill: int) -> Image.Image:
    side = max(img.size)
    canvas = Image.new("RGB", (side, side), (fill, fill, fill))
    canvas.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas


def variants(img: Image.Image):
    img = img.convert("RGB")
    return img, pad_square(img, 0), pad_square(img, 114)


def external_hashes(paths) -> np.ndarray:
    out = np.zeros((len(paths), 3), dtype=np.uint64)
    for i, p in enumerate(paths):
        with Image.open(p) as img:
            out[i] = [dhash_image(v) for v in variants(img)]
    return out


def residual(img: Image.Image, side: int = 128) -> np.ndarray:
    """Zero-mean, unit-norm detail of an image: grey thumbnail minus its heavy blur."""
    import cv2

    g = np.asarray(img.convert("L").resize((side, side), Image.Resampling.BILINEAR), dtype=np.float32)
    r = g - cv2.GaussianBlur(g, (0, 0), sigmaX=side / 16)
    r -= r.mean()
    n = np.linalg.norm(r)
    return r / n if n > 1e-6 else r


def correlation(ext_path: Path, train_path: Path, cache: dict) -> float:
    """Best residual correlation between the external frame (3 pad variants) and a training image."""
    if ext_path not in cache:
        with Image.open(ext_path) as img:
            cache[ext_path] = [residual(v) for v in variants(img)]
    if train_path not in cache:
        with Image.open(train_path) as img:
            cache[train_path] = residual(img)
    t = cache[train_path]
    return float(max((e * t).sum() for e in cache[ext_path]))


def self_test(ext: list[Path], min_corr: float, n: int = 50) -> dict:
    """The check must catch a resized/padded/re-encoded copy, and mostly the next frame of a clip."""
    import io
    import random

    rng = random.Random(0)
    sample = rng.sample(ext, min(n, len(ext)))
    by_name = {p.name: p for p in ext}
    copies, neighbours, tried = [], [], 0
    for p in sample:
        with Image.open(p) as img:
            sq = pad_square(img.convert("RGB"), 114).resize((640, 640), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        sq.save(buf, format="JPEG", quality=75)
        copy = Image.open(io.BytesIO(buf.getvalue()))
        ref = [residual(v) for v in variants(Image.open(p))]
        copies.append(max(float((r * residual(copy)).sum()) for r in ref))
        stem, frame = p.stem.rsplit("_f", 1)
        nxt = by_name.get(f"{stem}_f{int(frame) + 10:04d}.jpg")
        if nxt is not None:
            tried += 1
            with Image.open(nxt) as img:
                neighbours.append(max(float((r * residual(img)).sum()) for r in ref))
    return {
        "copies_caught": f"{sum(c >= min_corr for c in copies)}/{len(copies)}",
        "copy_correlation_min": round(min(copies), 3),
        "next_frame_caught": f"{sum(c >= min_corr for c in neighbours)}/{tried}",
        "next_frame_correlation_median": round(float(np.median(neighbours)), 3) if neighbours else None,
    }


def save_pairs(pairs, path: Path, n: int = 8, seed: int = 0) -> None:
    import random

    import cv2

    picks = random.Random(seed).sample(pairs, min(n, len(pairs)))
    rows = []
    for e, t, d in picks:
        a = cv2.resize(cv2.imread(str(e)), (320, 256))
        b = cv2.copyMakeBorder(cv2.resize(cv2.imread(str(t)), (256, 256)), 0, 0, 32, 32, cv2.BORDER_CONSTANT)
        cv2.putText(a, f"{e.stem} {d}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        rows.append(np.hstack([a, b]))
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.vstack(rows))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--external", type=Path, default=Path("data/external_svanstrom"))
    ap.add_argument("--train", type=Path, nargs="+", required=True, help="training image folders")
    ap.add_argument("--max-distance", type=int, default=4)
    ap.add_argument("--min-correlation", type=float, default=0.6, help="stage 2 bar")
    ap.add_argument("--out", type=Path, default=Path("results_external/leakage.json"))
    ap.add_argument(
        "--pairs-image", type=Path, default=None, help="save sample pairs here (stem gets _coarse/_confirmed)"
    )
    args = ap.parse_args(argv)

    ext = sorted(p for p in (args.external / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS)
    ext_h = external_hashes(ext)
    result = {
        "external_images": len(ext),
        "max_distance": args.max_distance,
        "min_correlation": args.min_correlation,
        "self_test": self_test(ext, args.min_correlation),
        "against": {},
    }
    print("self-test:", result["self_test"], flush=True)
    from dronedet.dedup import _popcount

    any_coarse = np.zeros(len(ext), dtype=bool)
    any_fine = np.zeros(len(ext), dtype=bool)
    cache: dict = {}
    coarse_pairs, fine_pairs = [], []
    for folder in args.train:
        train = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        train_h = hash_files(train)
        coarse = np.zeros(len(ext), dtype=bool)
        for k in range(3):
            coarse |= near_duplicates(ext_h[:, k], train_h, args.max_distance)
        fine = np.zeros(len(ext), dtype=bool)
        best_corr = []
        for i in np.flatnonzero(coarse):
            dist = np.min(np.stack([_popcount(ext_h[i, k] ^ train_h) for k in range(3)]), axis=0)
            cands = np.flatnonzero(dist <= args.max_distance)
            coarse_pairs.append((ext[i], train[cands[np.argmin(dist[cands])]], int(dist[cands].min())))
            c, j = max((correlation(ext[i], train[j], cache), j) for j in cands)
            best_corr.append(c)
            if c >= args.min_correlation:
                fine[i] = True
                fine_pairs.append((ext[i], train[j], round(c, 2)))
        any_coarse |= coarse
        any_fine |= fine
        result["against"][str(folder)] = {
            "images": len(train),
            "stage1_candidates_64bit": int(coarse.sum()),
            "near_duplicates_confirmed": int(fine.sum()),
            "highest_correlation_among_candidates": round(max(best_corr), 3) if best_corr else None,
            "examples": [ext[i].name for i in np.flatnonzero(fine)[:20]],
        }
        print(folder, len(train), "-> stage 1:", int(coarse.sum()), " stage 2:", int(fine.sum()), flush=True)
    result["stage1_candidates_64bit"] = int(any_coarse.sum())
    result["near_duplicate_external_images"] = int(any_fine.sum())
    if args.pairs_image:
        stem, suf = args.pairs_image.stem, args.pairs_image.suffix
        save_pairs(coarse_pairs, args.pairs_image.with_name(f"{stem}_coarse{suf}"))
        save_pairs(fine_pairs, args.pairs_image.with_name(f"{stem}_confirmed{suf}"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "against"}, indent=2))


if __name__ == "__main__":
    main()
