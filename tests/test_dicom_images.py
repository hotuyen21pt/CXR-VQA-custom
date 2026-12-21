"""The DICOM -> PNG planning around the competition data, without pydicom."""

from __future__ import annotations

import json
import os

import pytest

from vindr_cxr_vqa.dicom_images import (MARKER, build_image_dir,
                                        find_competition_root, find_converted,
                                        target_size)
from vindr_cxr_vqa.vindr import read_resize_factors


def _competition(tmp_path, ids):
    root = tmp_path / "input" / "competitions" / "vinbig"
    (root / "train").mkdir(parents=True)
    (root / "train.csv").write_text("image_id\n")
    for i in ids:
        (root / "train" / f"{i}.dicom").write_bytes(b"")
    return root


def _fake_convert(sizes):
    def convert(job):
        iid, _src, dst, max_side = job
        w, h = sizes[iid]
        open(dst, "wb").close()
        return iid, (w, h, *target_size(w, h, max_side)), ""
    return convert


def test_target_size_keeps_aspect_and_never_enlarges():
    assert target_size(2336, 2836, 1024) == (843, 1024)
    assert target_size(500, 400, 1024) == (500, 400)


def test_finds_the_attached_competition(tmp_path):
    root = _competition(tmp_path, ["a"])
    assert find_competition_root(str(tmp_path / "input")) == str(root)
    assert find_competition_root(str(tmp_path / "nowhere")) is None


def test_converts_only_the_asked_ids_into_the_old_layout(tmp_path):
    root = _competition(tmp_path, ["a", "b", "c"])
    out = tmp_path / "hr" / "dataset"
    sizes = {"a": (2000, 2500), "b": (3000, 2400)}
    s = build_image_dir(str(root), ["a", "b"], str(out), max_side=1000,
                        workers=1, expected=sizes,
                        convert=_fake_convert(sizes), log=lambda *_: None)
    img_dir = out / "train_data" / "train"
    assert sorted(os.listdir(img_dir)) == ["a.png", "b.png",
                                           "resize_factors.csv"]
    f = read_resize_factors(str(img_dir / "resize_factors.csv"))
    assert (f["a"]["width"], f["a"]["height"]) == (2000, 2500)
    assert (f["a"]["resized_width"], f["a"]["resized_height"]) == (800, 1000)
    assert s["n_images"] == 2 and not s["failed"]
    assert find_converted(str(tmp_path / "hr"), 1000) == str(out)
    assert find_converted(str(tmp_path / "hr"), 896) is None


def test_a_dicom_of_another_size_stops_the_run(tmp_path):
    root = _competition(tmp_path, ["a"])
    with pytest.raises(SystemExit, match="differ in size"):
        build_image_dir(str(root), ["a"], str(tmp_path / "o"), workers=1,
                        expected={"a": (100, 100)},
                        convert=_fake_convert({"a": (2000, 2500)}),
                        log=lambda *_: None)
    meta = json.loads((tmp_path / "o" / MARKER).read_text())
    assert meta["size_mismatch"] == {"a": [[2000, 2500], [100, 100]]}


def test_an_id_missing_from_the_competition_is_reported(tmp_path):
    root = _competition(tmp_path, ["a"])
    with pytest.raises(SystemExit, match="not in"):
        build_image_dir(str(root), ["a", "zz"], str(tmp_path / "o"),
                        workers=1, log=lambda *_: None)


def test_image_source_is_found_from_the_adapter_or_a_checkpoint(tmp_path):
    from vindr_cxr_vqa.dicom_images import read_image_source, write_image_source
    run = tmp_path / "outputs" / "medgemma-lora"
    ckpt = run / "checkpoint-900"
    ckpt.mkdir(parents=True)
    write_image_source(str(run), use_dicom=True, max_side=1024,
                       dataset_dir="/kaggle/input/x/dataset")
    for where in (run, ckpt):
        src = read_image_source(str(where))
        assert src["use_dicom"] is True and src["max_side"] == 1024


def test_an_adapter_without_image_source_reads_as_none(tmp_path):
    from vindr_cxr_vqa.dicom_images import read_image_source
    (tmp_path / "adapter").mkdir()
    assert read_image_source(str(tmp_path / "adapter")) is None
    assert read_image_source(None) is None


def test_images_root_prefers_the_224_bundle_over_the_dicom_dataset(tmp_path):
    from vindr_cxr_vqa.dicom_images import pick_images_root
    small, big = tmp_path / "bundle", tmp_path / "dicom"
    (small / "dataset").mkdir(parents=True)
    (big / "dataset").mkdir(parents=True)
    (big / "dataset" / MARKER).write_text("{}")
    assert pick_images_root([str(big), str(small)]) == str(small)
    assert pick_images_root([str(big)]) == str(big)
