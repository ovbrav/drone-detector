"""Export the trained model for deployment and measure what each format costs.

    python -m dronedet.benchmark

Exports models/drone-yolo26n.pt to ONNX (runs anywhere) and Core ML (Apple's
format, which can use the Neural Engine), in full and reduced precision, then
for each format measures:

- speed: median milliseconds per image over N held-out test images
- accuracy: mAP50 on a fixed sample of held-out test images, to show what
  (if anything) the faster formats give up

Writes results/speed.json and results/speed.md. Core ML needs macOS.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import traceback
from pathlib import Path

from .evaluate import APP_THRESHOLD, collect_predictions, list_images, read_yaml_paths
from .metrics import Score


def make_sample_yaml(data: Path, n: int, out: Path) -> Path:
    """A data.yaml whose test split is the first n test images (symlinks)."""
    test_dir = read_yaml_paths(data)["test"]
    root = out / "sample"
    for kind in ("images", "labels"):
        (root / "test" / kind).mkdir(parents=True, exist_ok=True)
    for img in list_images(test_dir)[:n]:
        lbl = img.parent.parent / "labels" / (img.stem + ".txt")
        for src, dst in (
            (img, root / "test" / "images" / img.name),
            (lbl, root / "test" / "labels" / lbl.name),
        ):
            if src.exists() and not dst.exists():
                dst.symlink_to(src.resolve())
    yaml = root / "data.yaml"
    yaml.write_text(
        f"path: {root.resolve()}\ntrain: test/images\nval: test/images\ntest: test/images\nnames:\n  0: drone\n"
    )
    return yaml


def time_model(model, images, device: str, imgsz: int, warmup: int = 10) -> dict:
    """Median inference and end-to-end (pre + inference + post) ms per image."""
    for p in images[:warmup]:
        model.predict(str(p), imgsz=imgsz, device=device, verbose=False)
    inf, total = [], []
    for p in images:
        r = model.predict(str(p), imgsz=imgsz, device=device, verbose=False)[0]
        inf.append(r.speed["inference"])
        total.append(r.speed["preprocess"] + r.speed["inference"] + r.speed["postprocess"])
    return {
        "inference_ms": round(statistics.median(inf), 2),
        "end_to_end_ms": round(statistics.median(total), 2),
    }


def size_mb(path: Path) -> float:
    if path.is_dir():  # .mlpackage is a folder
        return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6, 1)
    return round(path.stat().st_size / 1e6, 1)


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def to_markdown(r: dict) -> str:
    lines = [
        "# Deployment formats: speed vs accuracy",
        "",
        f"Measured on {r['machine']}. Speed is the median over {r['timed_images']} held-out test images "
        f"at {r['imgsz']}px, one image at a time. Accuracy columns use {r['accuracy_images']} held-out "
        f"test images; recall is at confidence {APP_THRESHOLD}.",
        "",
        "| Format | Runs on | Size (MB) | Inference (ms) | End to end (ms) | FPS | mAP50 | Recall "
        "| Small-drone recall |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in r["formats"]:
        if "error" in row:
            lines.append(f"| {row['name']} | {row['device']} | - | failed: {row['error']} | | | | | |")
            continue
        fps = 1000 / row["end_to_end_ms"]
        lines.append(
            f"| {row['name']} | {row['device']} | {row['size_mb']} | {row['inference_ms']:.1f} "
            f"| {row['end_to_end_ms']:.1f} | {fps:.0f} | {row['mAP50']:.1%} | {row['recall']:.1%} "
            f"| {_pct(row['small_recall'])} |"
        )
    return "\n".join(lines) + "\n"


def run(
    weights: Path = Path("models/drone-yolo26n.pt"),
    data: Path = Path("data/subset/data.yaml"),
    imgsz: int = 640,
    n_time: int = 200,
    n_acc: int = 1000,
    out: Path = Path("results"),
) -> dict:
    from ultralytics import YOLO

    from .train import pick_device

    work = Path("runs/benchmark")
    sample_yaml = make_sample_yaml(data, n_acc, work)
    images = list_images(read_yaml_paths(data)["test"])[:n_time]
    gpu = pick_device()
    is_mac = platform.system() == "Darwin"

    # name, export kwargs (None = original .pt), device to run on
    plan = [
        ("PyTorch", None, "cpu"),
        ("PyTorch", None, gpu),
        ("ONNX", {"format": "onnx"}, "cpu"),
    ]
    if is_mac:
        plan += [
            ("Core ML FP16", {"format": "coreml", "half": True}, "cpu"),
            ("Core ML INT8", {"format": "coreml", "int8": True}, "cpu"),
        ]

    rows = []
    for name, export_kwargs, device in plan:
        if name == "PyTorch" and device == "cpu" and gpu == "cpu" and rows:
            continue
        label = "Apple Neural Engine/GPU (Core ML picks)" if name.startswith("Core ML") else device
        row = {"name": name, "device": label}
        try:
            path = weights
            if export_kwargs:
                exported = YOLO(str(weights)).export(imgsz=imgsz, **export_kwargs)
                path = Path(exported)
                # keep each variant: Ultralytics reuses the same output name
                suffix = "-int8" if export_kwargs.get("int8") else "-fp16" if export_kwargs.get("half") else ""
                if suffix:
                    target = path.with_name(path.stem + suffix + path.suffix)
                    if target.exists():
                        import shutil

                        shutil.rmtree(target) if target.is_dir() else target.unlink()
                    path = path.rename(target)
            model = YOLO(str(path), task="detect")
            row.update(time_model(model, images, device, imgsz))
            val = YOLO(str(path), task="detect").val(
                data=str(sample_yaml),
                split="test",
                imgsz=imgsz,
                batch=1,
                device=device,
                plots=False,
                verbose=False,
                project=str(work),
                name="val",
                exist_ok=True,
            )
            row["mAP50"] = round(float(val.box.map50), 4)
            # precision / recall / small-drone recall at the app's threshold, same sample
            score = Score()
            sample_imgs = list_images(sample_yaml.parent / "test" / "images")
            for _, preds, gts in collect_predictions(model, sample_imgs, imgsz, device=device):
                score.add([p for p in preds if p[1] >= APP_THRESHOLD], gts)
            d = score.as_dict()
            row.update(precision=d["precision"], recall=d["recall"], small_recall=d["recall_by_size"]["small"])
            row["size_mb"] = size_mb(path)
            row["file"] = str(path)
        except Exception as exc:  # report, don't hide, a format that fails
            traceback.print_exc()
            row["error"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        rows.append(row)
        print(row)

    machine = f"{platform.system()} {platform.machine()}"
    if is_mac:
        import subprocess

        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        machine = chip.stdout.strip() or machine
    result = {
        "machine": machine,
        "imgsz": imgsz,
        "timed_images": len(images),
        "accuracy_images": n_acc,
        "formats": rows,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "speed.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "speed.md").write_text(to_markdown(result))
    print(to_markdown(result))
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=Path("models/drone-yolo26n.pt"))
    ap.add_argument("--data", type=Path, default=Path("data/subset/data.yaml"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--time-images", type=int, default=200)
    ap.add_argument("--accuracy-images", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    run(args.weights, args.data, args.imgsz, args.time_images, args.accuracy_images, args.out)


if __name__ == "__main__":
    main()
