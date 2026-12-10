"""Record docs/demo.gif: the web app finding drones in the example images.

    python scripts/make_demo_gif.py

Starts the Gradio app, drives it with a headless Chromium (Playwright),
screenshots each step and stitches the frames into a GIF.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PORT = 7861


def wait_for(url: str, timeout: float = 120) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            urllib.request.urlopen(url, timeout=2)
            return
        except Exception:
            time.sleep(1)
    raise SystemExit(f"app did not start at {url}")


def record(examples: list[Path], frames_dir: Path, width: int = 1200, height: int = 760) -> list[Path]:
    from playwright.sync_api import sync_playwright

    shots = []

    def snap(page, hold: int = 1):
        path = frames_dir / f"{len(shots):03d}.png"
        page.screenshot(path=str(path))
        shots.extend([path] * hold)

    with sync_playwright() as p:
        # CHROMIUM_PATH lets you reuse an already-installed Chromium.
        exe = os.environ.get("CHROMIUM_PATH")
        browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": height})
        page.goto(f"http://127.0.0.1:{PORT}")
        page.wait_for_selector("text=Detect drones")
        page.evaluate("window.scrollTo(0, 120)")
        snap(page, 2)
        for ex in examples:
            page.locator("input[type=file]").first.set_input_files(str(ex))
            page.wait_for_timeout(1200)
            snap(page, 1)
            page.get_by_role("button", name="Detect drones").first.click()
            page.wait_for_selector("text=/Found|No drones/", timeout=60000)
            page.wait_for_timeout(800)
            snap(page, 3)
            # clear the input for the next example
            clear = page.get_by_label("Clear").first
            if clear.count():
                clear.click()
                page.wait_for_timeout(400)
        browser.close()
    return shots


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "demo.gif")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args(argv)

    examples = sorted((ROOT / "examples").glob("*.jpg"))[: args.examples]
    if not examples:
        raise SystemExit("no images in examples/")
    frames_dir = ROOT / "docs" / "_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    env = {"GRADIO_SERVER_PORT": str(PORT), "GRADIO_ANALYTICS_ENABLED": "False"}
    server = subprocess.Popen([sys.executable, "app.py"], cwd=ROOT, env={**os.environ, **env})
    try:
        wait_for(f"http://127.0.0.1:{PORT}")
        shots = record(examples, frames_dir)
    finally:
        server.terminate()

    frames = [Image.open(p).convert("RGB").resize((900, 570), Image.Resampling.LANCZOS) for p in shots]
    frames = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=900, loop=0, optimize=True)
    for p in frames_dir.glob("*.png"):
        p.unlink()
    frames_dir.rmdir()
    print(f"wrote {args.out} ({args.out.stat().st_size // 1024} KB, {len(frames)} frames)")


if __name__ == "__main__":
    main()
