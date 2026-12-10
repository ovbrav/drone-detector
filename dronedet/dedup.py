"""Find test images that are near-copies of training images.

Many drone datasets are frames cut from videos. If frame 100 of a clip is in
the training set and frame 101 is in the test set, the "test" is mostly a
memory check, and the score looks better than the model really is.

We fingerprint every image with a difference hash (dHash): shrink it to 9x8
grayscale and record, for each pixel, whether it is brighter than its right
neighbour. That gives 64 bits. Two images whose fingerprints differ in only a
few bits look almost the same.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def dhash(path: str | Path, size: int = 8) -> int:
    """64-bit difference hash of an image file."""
    with Image.open(path) as img:
        small = img.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    px = np.asarray(small, dtype=np.int16)
    bits = (px[:, 1:] > px[:, :-1]).flatten()
    return int(np.packbits(bits).view(">u8")[0])


def hash_files(paths) -> np.ndarray:
    return np.array([dhash(p) for p in paths], dtype=np.uint64)


def _popcount(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):  # numpy >= 2.0
        return np.bitwise_count(x)
    # Fallback: count bits byte by byte.
    as_bytes = x.view(np.uint8).reshape(*x.shape, 8)
    return np.unpackbits(as_bytes, axis=-1).sum(axis=-1)


def near_duplicates(test_hashes, train_hashes, max_distance: int = 4, chunk: int = 512):
    """Return a bool array: True where a test image is within max_distance bits
    of any training image."""
    test_hashes = np.asarray(test_hashes, dtype=np.uint64)
    train_hashes = np.asarray(train_hashes, dtype=np.uint64)
    out = np.zeros(len(test_hashes), dtype=bool)
    if len(train_hashes) == 0:
        return out
    for start in range(0, len(test_hashes), chunk):
        block = test_hashes[start : start + chunk, None] ^ train_hashes[None, :]
        out[start : start + chunk] = (_popcount(block) <= max_distance).any(axis=1)
    return out
