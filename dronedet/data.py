"""Download the Seraphim drone dataset and build the training subset.

Seraphim (CC BY 4.0) pools 23 public drone datasets into one YOLO-format set:
about 75k training images and 8k test images, one class ("drone").

    python -m dronedet.data download            # ~9 GB into data/raw
    python -m dronedet.data split --train 20000 # builds data/subset + data.yaml

The official test split is never touched by training: we carve our own
validation set out of the training images, so "test" stays a true hold-out.
"""

from __future__ import annotations

import argparse
import random
import shutil
import zipfile
from pathlib import Path

DATASET_REPO = "lgrzybowski/seraphim-drone-detection-dataset"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DATA_DIR = Path("data")


def download(dest: Path = DATA_DIR / "raw") -> Path:
    """Download the dataset zips from Hugging Face and unpack them into
    dest/<split>/images and dest/<split>/labels."""
    from huggingface_hub import snapshot_download  # only needed here

    zips_dir = dest / "_zips"
    snapshot_download(repo_id=DATASET_REPO, repo_type="dataset", local_dir=zips_dir)
    unpack(zips_dir, dest)
    return dest


def unpack(zips_dir: Path, dest: Path) -> dict:
    """Extract every zip under zips_dir/<split>/{images,labels}/ and flatten the
    files into dest/<split>/{images,labels}/. Returns file counts."""
    counts = {}
    for archive in sorted(zips_dir.rglob("*.zip")):
        rel = archive.relative_to(zips_dir).parts
        split = rel[0]
        kind = "labels" if "labels" in rel else "images"
        out = dest / split / kind
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                name = Path(info.filename).name
                if info.is_dir() or name.startswith("."):
                    continue
                suffix = Path(name).suffix.lower()
                if kind == "images" and suffix not in IMAGE_EXTS:
                    continue
                if kind == "labels" and suffix != ".txt":
                    continue
                with zf.open(info) as src, open(out / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                counts[(split, kind)] = counts.get((split, kind), 0) + 1
    return counts


def list_pairs(split_dir: Path) -> list[tuple[Path, Path]]:
    """(image, label) pairs in split_dir/images + split_dir/labels, sorted.
    Images without a label file are skipped."""
    labels = {p.stem: p for p in (split_dir / "labels").glob("*.txt")}
    pairs = []
    for img in sorted((split_dir / "images").iterdir()):
        if img.suffix.lower() in IMAGE_EXTS and img.stem in labels:
            pairs.append((img, labels[img.stem]))
    return pairs


def _link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        dst.symlink_to(src.resolve())
    except OSError:  # e.g. Windows without symlink rights
        shutil.copy2(src, dst)


def make_split(
    raw: Path = DATA_DIR / "raw",
    out: Path = DATA_DIR / "subset",
    n_train: int = 20000,
    n_val: int = 2000,
    n_test: int | None = None,
    seed: int = 0,
    negatives: Path | None = None,
    neg_val_share: float = 0.1,
) -> dict:
    """Build out/{train,val,test} as symlinks into raw/ and write out/data.yaml.

    train and val are disjoint random samples of raw/train.
    test is raw/test (all of it, or a random n_test sample).
    The same seed always gives the same split.

    negatives: an optional folder of drone-free images (images/ + empty
    labels/). They are added to train and val as "background" images, which
    teaches the model what is NOT a drone. neg_val_share of them go to val.
    """
    pool = list_pairs(raw / "train")
    rng = random.Random(seed)
    rng.shuffle(pool)
    if n_train + n_val > len(pool):
        raise ValueError(f"asked for {n_train + n_val} images but raw/train has {len(pool)}")
    val, train = pool[:n_val], pool[n_val : n_val + n_train]

    test = list_pairs(raw / "test")
    if n_test is not None and n_test < len(test):
        test = random.Random(seed).sample(test, n_test)

    neg_train, neg_val = [], []
    if negatives is not None:
        negs = list_pairs(negatives)
        random.Random(seed).shuffle(negs)
        k = round(len(negs) * neg_val_share)
        neg_val, neg_train = negs[:k], negs[k:]
        train, val = train + neg_train, val + neg_val

    if out.exists():
        shutil.rmtree(out)
    for name, pairs in (("train", train), ("val", val), ("test", test)):
        for img, lbl in pairs:
            _link(img, out / name / "images" / img.name)
            _link(lbl, out / name / "labels" / lbl.name)

    yaml_path = out / "data.yaml"
    yaml_path.write_text(
        f"path: {out.resolve()}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: drone\n"
    )
    return {
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "background_train": len(neg_train),
        "background_val": len(neg_val),
        "yaml": str(yaml_path),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="download + unpack the dataset (~9 GB)")
    d.add_argument("--dest", type=Path, default=DATA_DIR / "raw")
    s = sub.add_parser("split", help="build the train/val/test subset")
    s.add_argument("--raw", type=Path, default=DATA_DIR / "raw")
    s.add_argument("--out", type=Path, default=DATA_DIR / "subset")
    s.add_argument("--train", type=int, default=20000)
    s.add_argument("--val", type=int, default=2000)
    s.add_argument("--test", type=int, default=None, help="default: the whole test split")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--negatives", type=Path, default=None, help="drone-free images to add as backgrounds")
    args = ap.parse_args(argv)

    if args.cmd == "download":
        print(f"downloaded to {download(args.dest)}")
    else:
        print(make_split(args.raw, args.out, args.train, args.val, args.test, args.seed, args.negatives))


if __name__ == "__main__":
    main()
