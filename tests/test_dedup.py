import cv2
import numpy as np

from dronedet.dedup import dhash, hash_files, near_duplicates


def _save(path, img):
    cv2.imwrite(str(path), img)
    return path


def test_dhash_flags_near_copies_but_not_different_images(tmp_path):
    rng = np.random.default_rng(0)
    base = (rng.random((64, 64, 3)) * 255).astype(np.uint8)
    base = cv2.GaussianBlur(base, (9, 9), 0)
    a = _save(tmp_path / "a.png", base)
    b = _save(tmp_path / "b.png", np.clip(base.astype(int) + 6, 0, 255).astype(np.uint8))  # brighter copy
    c = _save(tmp_path / "c.png", cv2.flip(base, 1))  # mirrored: a different picture
    ha, hb, hc = (dhash(p) for p in (a, b, c))
    assert bin(ha ^ hb).count("1") <= 4
    assert bin(ha ^ hc).count("1") > 10


def test_near_duplicates_vectorised():
    train = np.array([0b0000, 0xFFFF], dtype=np.uint64)
    test = np.array([0b0001, 0b0111_1111, 0xFFFE], dtype=np.uint64)
    assert near_duplicates(test, train, max_distance=2).tolist() == [True, False, True]
    assert near_duplicates(test, np.array([], dtype=np.uint64)).tolist() == [False] * 3


def test_hash_files_returns_uint64(tmp_path):
    p = _save(tmp_path / "x.png", np.zeros((10, 10, 3), np.uint8))
    out = hash_files([p, p])
    assert out.dtype == np.uint64 and out[0] == out[1]
