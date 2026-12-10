"""Upload the demo to a Hugging Face Space.

    hf auth login                        # once, paste a token with "write" access
    python scripts/deploy_space.py       # creates ovbrav/drone-detector (private)

Uploads only what the app needs: app.py, the dronedet package, the trained
weights, example images and the evaluation results.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SPACE_README = """---
title: Drone Detector
emoji: 🛸
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
license: agpl-3.0
short_description: YOLO26 fine-tuned to find drones in images and video
---

Live demo for [{repo}](https://github.com/{repo}). Upload a photo or a short video and
the model draws a box around each drone it finds. See the GitHub repo for training code,
evaluation results and limitations.

Dataset: Seraphim Drone Detection Dataset (CC BY 4.0). Model: Ultralytics YOLO26 (AGPL-3.0).
"""

INCLUDE = [
    "app.py",
    "requirements.txt",
    "LICENSE",
    "dronedet/__init__.py",
    "dronedet/detect.py",
    "models/drone-yolo26n-v2.pt",
    "results_v2/metrics.json",
]


def stage(dest: Path, github_repo: str) -> list[str]:
    files = list(INCLUDE) + [str(p.relative_to(ROOT)) for p in sorted((ROOT / "examples").glob("*.jpg"))]
    for rel in files:
        src = ROOT / rel
        if not src.exists():
            raise SystemExit(f"missing {rel}: train and evaluate first")
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / rel)
    (dest / "README.md").write_text(SPACE_README.format(repo=github_repo), encoding="utf-8")
    # System packages: ffmpeg for video, libgl1 for OpenCV (pulled in by Ultralytics).
    (dest / "packages.txt").write_text("ffmpeg\nlibgl1\n")
    return files


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", default="ovbrav/drone-detector")
    ap.add_argument("--github", default="ovbrav/drone-detector")
    ap.add_argument("--public", action="store_true", help="make the Space public (default: private)")
    args = ap.parse_args(argv)

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="gradio", private=not args.public, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        files = stage(Path(tmp), args.github)
        api.upload_folder(folder_path=tmp, repo_id=args.space, repo_type="space", commit_message="Update demo")
    print(f"uploaded {len(files) + 2} files -> https://huggingface.co/spaces/{args.space}")
    print("Set the token with `hf auth login`, or HF_TOKEN in the environment for one run.")


if __name__ == "__main__":
    main()
