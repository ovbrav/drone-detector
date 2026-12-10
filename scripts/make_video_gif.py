"""Turn a drone video into docs/video-demo.gif with boxes and the FPS counter.

python scripts/make_video_gif.py path/to/clip.mp4 [--seconds 6]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dronedet.detect import DEFAULT_WEIGHTS, load_model, process_video  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "video-demo.gif")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--every", type=int, default=2, help="keep every Nth frame to keep the GIF small")
    args = ap.parse_args(argv)

    model = load_model(str(ROOT / DEFAULT_WEIGHTS))
    with tempfile.TemporaryDirectory() as tmp:
        annotated = Path(tmp) / "out.mp4"
        stats = process_video(model, args.video, annotated, conf=args.conf, max_seconds=args.seconds)
        reader = imageio.get_reader(str(annotated))
        fps = reader.get_meta_data().get("fps", 25)
        frames = []
        for i, frame in enumerate(reader):
            if i % args.every:
                continue
            img = Image.fromarray(frame)
            img = img.resize((args.width, round(img.height * args.width / img.width)), Image.Resampling.LANCZOS)
            frames.append(img.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
        reader.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=round(1000 * args.every / fps), loop=0)
    print(f"wrote {args.out} ({args.out.stat().st_size // 1024} KB), stats: {stats}")


if __name__ == "__main__":
    main()
