"""Publish the in-browser demo (web/) as a free static Hugging Face Space.

    python scripts/build_web.py          # export the model, fetch the runtime
    hf auth login                        # once, with a token that has "write" access
    python scripts/deploy_space.py       # creates/updates ovbrav/drone-detector (private)

The model runs in the visitor's browser with ONNX Runtime Web (WebGPU, or
WebAssembly on the CPU), so the Space is plain static files: no server, and
free to host.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"

# Cross-origin isolation lets ONNX Runtime use several CPU threads (SharedArrayBuffer).
SPACE_README = """---
title: Drone Detector
emoji: 🛸
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: agpl-3.0
short_description: YOLO26 drone detector that runs in your browser
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

Live demo for [{repo}](https://github.com/{repo}). Upload a photo or video, or use your camera:
the model draws a box around each drone it finds. It runs entirely in your browser with
ONNX Runtime Web, so nothing you upload leaves your device.

Dataset: Seraphim Drone Detection Dataset (CC BY 4.0). Model: Ultralytics YOLO26 (AGPL-3.0).
"""

SKIP = {"package.json", "tests_js", "node_modules"}
REQUIRED = [
    "index.html",
    "app.js",
    "detect.js",
    "style.css",
    "metrics.js",
    "model/drone-yolo26n-v3.onnx",
    "vendor/ort/ort.webgpu.bundle.min.mjs",
]


def stage(dest: Path, github_repo: str, web: Path = WEB) -> list[str]:
    for rel in REQUIRED:
        if not (web / rel).exists():
            raise SystemExit(f"missing web/{rel}: run `python scripts/build_web.py` first")
    files = []
    for src in sorted(web.rglob("*")):
        rel = src.relative_to(web)
        if src.is_dir() or rel.parts[0] in SKIP or src.name.startswith("."):
            continue
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest / rel)
        files.append(str(rel))
    (dest / "README.md").write_text(SPACE_README.format(repo=github_repo), encoding="utf-8")
    return files


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", default="ovbrav/drone-detector")
    ap.add_argument("--github", default="ovbrav/drone-detector")
    ap.add_argument("--public", action="store_true", help="make the Space public (default: private)")
    args = ap.parse_args(argv)

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="static", private=not args.public, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        files = stage(Path(tmp), args.github)
        api.upload_folder(
            folder_path=tmp,
            repo_id=args.space,
            repo_type="space",
            commit_message="Update demo",
        )
    print(f"uploaded {len(files) + 1} files -> https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
