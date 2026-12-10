import zipfile

import pytest

from dronedet.data import list_pairs, make_split, unpack


def test_list_pairs_skips_unlabeled(raw_dataset):
    (raw_dataset / "train" / "images" / "orphan.jpg").write_bytes(b"x")
    pairs = list_pairs(raw_dataset / "train")
    assert len(pairs) == 30
    assert all(img.stem == lbl.stem for img, lbl in pairs)


def test_split_is_disjoint_deterministic_and_keeps_test_untouched(raw_dataset, tmp_path):
    out = tmp_path / "subset"
    info = make_split(raw_dataset, out, n_train=20, n_val=5, seed=3)
    assert (info["train"], info["val"], info["test"]) == (20, 5, 10)
    train = {p.name for p in (out / "train" / "images").iterdir()}
    val = {p.name for p in (out / "val" / "images").iterdir()}
    test = {p.name for p in (out / "test" / "images").iterdir()}
    assert not train & val and not (train | val) & test
    assert test == {p.name for p in (raw_dataset / "test" / "images").iterdir()}
    # labels follow images
    assert {p.stem for p in (out / "train" / "labels").iterdir()} == {n[:-4] for n in train}

    again = make_split(raw_dataset, tmp_path / "again", n_train=20, n_val=5, seed=3)
    assert again["train"] == 20
    assert {p.name for p in (tmp_path / "again" / "train" / "images").iterdir()} == train

    yaml = (out / "data.yaml").read_text()
    assert "test: test/images" in yaml and "0: drone" in yaml


def test_split_rejects_too_many(raw_dataset, tmp_path):
    with pytest.raises(ValueError):
        make_split(raw_dataset, tmp_path / "s", n_train=30, n_val=5)


def test_test_sample(raw_dataset, tmp_path):
    info = make_split(raw_dataset, tmp_path / "s", n_train=5, n_val=5, n_test=4)
    assert info["test"] == 4


def test_unpack_flattens_zip_batches(raw_dataset, tmp_path):
    zips = tmp_path / "zips"
    for split in ("train", "test"):
        for kind in ("images", "labels"):
            folder = zips / split / kind
            folder.mkdir(parents=True)
            with zipfile.ZipFile(folder / "batch_001.zip", "w") as zf:
                for f in (raw_dataset / split / kind).iterdir():
                    zf.write(f, f"nested/dir/{f.name}")
                zf.writestr("nested/.DS_Store", "junk")
                zf.writestr("nested/readme.md", "junk")
    dest = tmp_path / "unpacked"
    counts = unpack(zips, dest)
    assert counts[("train", "images")] == 30 and counts[("test", "labels")] == 10
    assert len(list_pairs(dest / "train")) == 30


def test_split_adds_background_images(raw_dataset, tmp_path):
    from tests.conftest import write_split

    negs = tmp_path / "negs"
    write_split(negs.parent / "negs_root", "x", 10, seed=9, empty_every=1)  # all empty
    negs = negs.parent / "negs_root" / "x"
    info = make_split(raw_dataset, tmp_path / "s", n_train=10, n_val=5, negatives=negs, neg_val_share=0.2)
    assert (info["background_train"], info["background_val"]) == (8, 2)
    assert (info["train"], info["val"], info["test"]) == (18, 7, 10)
    neg_names = {p.name for p in (negs / "images").iterdir()}
    test_names = {p.name for p in (tmp_path / "s" / "test" / "images").iterdir()}
    assert not neg_names & test_names
