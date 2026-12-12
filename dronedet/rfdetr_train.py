"""Fine-tune RF-DETR (Apache-2.0) on the same data as v3.

    python -m dronedet.rfdetr_data                 # once: COCO layout in data/rfdetr_v2
    python -m dronedet.rfdetr_train --size small --epochs 12

RF-DETR is a detection transformer from Roboflow with a DINOv2 backbone. Only
the Apache-2.0 sizes are allowed here (nano, small, medium, large); the
smaller and larger "plus" sizes are under a different licence and live in a
separate package that this project does not install. No Ultralytics code is
used, so a model trained this way carries no AGPL obligations.

The best checkpoint on validation (COCO mAP50-95, EMA weights) is copied to
models/drone-rfdetr-<size>.pth, with the settings in a .json next to it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

SIZES = ("nano", "small", "medium", "large")  # Apache-2.0 only


def model_class(size: str):
    import rfdetr

    if size not in SIZES:
        raise ValueError(f"size must be one of {SIZES} (Apache-2.0 sizes only)")
    return getattr(rfdetr, f"RFDETR{size.capitalize()}")


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train(
    size: str = "small",
    data: Path = Path("data/rfdetr_v2"),
    epochs: int = 12,
    resolution: int | None = None,
    batch: int = 8,
    grad_accum: int = 2,
    lr: float = 1e-4,
    patience: int = 3,
    workers: int = 8,
    device: str | None = None,
    out_dir: Path = Path("runs/rfdetr"),
    out: Path | None = None,
    seed: int = 0,
) -> Path:
    device = device or pick_device()
    cls = model_class(size)
    model = cls(resolution=resolution) if resolution else cls()
    resolution = model.model_config.resolution
    run_dir = out_dir / f"{size}-{resolution}"
    start = time.time()
    kwargs = dict(
        dataset_dir=str(data),
        epochs=epochs,
        batch_size=batch,
        grad_accum_steps=grad_accum,
        lr=lr,
        output_dir=str(run_dir),
        device=device,
        num_workers=workers,
        early_stopping=True,
        early_stopping_patience=patience,
        early_stopping_use_ema=True,
        checkpoint_interval=1,
        tensorboard=False,
        progress_bar="tqdm",
        seed=seed,
        class_names=["drone"],
    )
    model.train(**kwargs)
    minutes = round((time.time() - start) / 60, 1)

    best = run_dir / "checkpoint_best_total.pth"
    out = out or Path(f"models/drone-rfdetr-{size}.pth")
    out.parent.mkdir(parents=True, exist_ok=True)
    if best.exists():
        shutil.copy2(best, out)
    info = {
        "architecture": f"RF-DETR {size}",
        "licence": "Apache-2.0",
        "data": str(data),
        "epochs_requested": epochs,
        "resolution": resolution,
        "batch": batch,
        "grad_accum": grad_accum,
        "lr": lr,
        "early_stopping_patience": patience,
        "device": device,
        "seed": seed,
        "train_minutes": minutes,
        "run_dir": str(run_dir),
    }
    out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"saved {out}  ({minutes} min on {device})")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", default="small", choices=SIZES)
    ap.add_argument("--data", type=Path, default=Path("data/rfdetr_v2"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--resolution", type=int, default=None, help="default: the size's own (small: 512)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3, help="early stopping, in epochs without val mAP gain")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/rfdetr"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    train(
        args.size,
        args.data,
        args.epochs,
        args.resolution,
        args.batch,
        args.grad_accum,
        args.lr,
        args.patience,
        args.workers,
        args.device,
        args.out_dir,
        args.out,
        args.seed,
    )


if __name__ == "__main__":
    main()
