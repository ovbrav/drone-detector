"""Shared fixtures: a tiny fake drone dataset drawn with numpy, so tests
never need the real 9 GB download."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pytest


def draw_scene(rng: random.Random, size: int = 128, n_drones: int = 1):
    """A sky gradient with n dark 'quadcopter' crosses. Returns (rgb, yolo_lines)."""
    top = np.array([rng.randint(150, 200), rng.randint(180, 220), 255], dtype=np.float32)
    bottom = np.array([235, 240, 250], dtype=np.float32)
    t = np.linspace(0, 1, size, dtype=np.float32)[:, None, None]
    img = (top * (1 - t) + bottom * t).repeat(size, axis=1).astype(np.uint8)
    img = np.ascontiguousarray(img)
    lines = []
    for _ in range(n_drones):
        s = rng.randint(10, 30)
        cx, cy = rng.randint(s, size - s), rng.randint(s, size - s)
        cv2.line(img, (cx - s, cy - s), (cx + s, cy + s), (30, 30, 30), 3)
        cv2.line(img, (cx - s, cy + s), (cx + s, cy - s), (30, 30, 30), 3)
        for dx, dy in ((-s, -s), (s, s), (-s, s), (s, -s)):
            cv2.circle(img, (cx + dx, cy + dy), max(2, s // 4), (50, 50, 50), -1)
        half = s + max(2, s // 4)
        lines.append(f"0 {cx / size:.6f} {cy / size:.6f} {2 * half / size:.6f} {2 * half / size:.6f}")
    return img, lines


def write_split(root: Path, split: str, n: int, seed: int, empty_every: int = 5) -> None:
    rng = random.Random(seed)
    (root / split / "images").mkdir(parents=True, exist_ok=True)
    (root / split / "labels").mkdir(parents=True, exist_ok=True)
    for i in range(n):
        n_drones = 0 if i % empty_every == empty_every - 1 else rng.randint(1, 2)
        img, lines = draw_scene(rng, n_drones=n_drones)
        name = f"{split}_{seed}_{i:04d}"
        cv2.imwrite(str(root / split / "images" / f"{name}.jpg"), img[:, :, ::-1])
        (root / split / "labels" / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


@pytest.fixture
def raw_dataset(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    write_split(raw, "train", 30, seed=1)
    write_split(raw, "test", 10, seed=2)
    return raw
