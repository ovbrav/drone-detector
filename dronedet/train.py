"""Fine-tune a YOLO26 detector on the drone subset.

    python -m dronedet.train                     # sensible defaults
    python -m dronedet.train --epochs 5 --fraction 0.1   # quick trial run

We start from weights pre-trained on COCO (80 everyday object classes) and
teach the model one new class, "drone". Starting from a trained model instead
of random weights is called transfer learning; it needs far less data and time.

The best checkpoint (by validation mAP) is copied to models/drone-yolo26n.pt.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

DEFAULT_OUT = Path("models/drone-yolo26n.pt")


def pick_device() -> str:
    """Apple GPU (mps) on a Mac, NVIDIA GPU (0) if present, else CPU."""
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train(
    data: str = "data/subset/data.yaml",
    model: str = "yolo26n.pt",
    epochs: int = 40,
    imgsz: int = 640,
    batch: int = 32,
    device: str | None = None,
    fraction: float = 1.0,
    patience: int = 10,
    out: Path = DEFAULT_OUT,
    project: str = "runs",
    name: str = "drone",
    seed: int = 0,
) -> Path:
    from ultralytics import YOLO

    device = device or pick_device()
    start = time.time()
    yolo = YOLO(model)
    yolo.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        fraction=fraction,
        patience=patience,  # stop early if validation stops improving
        project=project,
        name=name,
        exist_ok=True,
        seed=seed,
        deterministic=True,
        plots=True,
    )
    save_dir = Path(yolo.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out)

    info = {
        "base_model": model,
        "data": data,
        "epochs_requested": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "device": device,
        "fraction": fraction,
        "seed": seed,
        "train_minutes": round((time.time() - start) / 60, 1),
        "run_dir": str(save_dir),
    }
    out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"saved {out}  ({info['train_minutes']} min on {device})")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/subset/data.yaml")
    ap.add_argument("--model", default="yolo26n.pt", help="starting weights")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None, help="mps, cpu, 0 ... (default: auto)")
    ap.add_argument("--fraction", type=float, default=1.0, help="use this share of the training images")
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default="drone")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    train(**vars(args))


if __name__ == "__main__":
    main()
