"""Full-resolution images straight from the VinDr-CXR DICOMs.

The image bundle the notebooks attached so far holds 224 x 224 PNGs, while
MedGemma looks at 896 x 896: every X-ray was upscaled four-fold before the
model saw it, which is a poor basis for drawing boxes. The Kaggle competition
"vinbigdata-chest-xray-abnormalities-detection" ships the same 15,000 training
images as DICOMs (same image ids, ~200 GB in all). Attached as an input it is
mounted read-only, so nothing is downloaded; this module converts only the
images the VQA release uses (4,394) into PNGs laid out exactly like the old
bundle, so the rest of the pipeline only needs ``paths.dataset_dir`` changed.

Box targets are ``norm1000`` -- relative to the original width and height --
so a different PNG resolution leaves every label valid. :func:`build_image_dir`
checks that each DICOM's size matches the one the dataset was built with.

pydicom, numpy and Pillow are imported lazily: the planning helpers run on a
bare CPU install.
"""

from __future__ import annotations

import csv
import json
import os
from typing import Callable, Iterable

COMPETITION = "vinbigdata-chest-xray-abnormalities-detection"
MARKER = "DICOM_SOURCE.json"
FACTORS_HEADER = ("image_id", "original_height", "original_width",
                  "target_height", "target_width",
                  "resize_factor_h", "resize_factor_w")


def find_competition_root(root: str = "/kaggle/input",
                          max_depth: int = 5) -> str | None:
    """The attached competition directory: ``train.csv`` next to ``train/``
    holding ``.dicom`` files. ``None`` when it is not attached."""
    if not os.path.isdir(root):
        return None
    base = root.rstrip("/\\").count(os.sep)
    for dirpath, dirnames, files in os.walk(root):
        if dirpath.count(os.sep) - base >= max_depth:
            dirnames[:] = []
        if "train.csv" in files and "train" in dirnames:
            train = os.path.join(dirpath, "train")
            if any(f.endswith(".dicom") for f in os.listdir(train)[:50]):
                return dirpath
        # Never descend into an image folder: 15,000 entries for nothing.
        dirnames[:] = [d for d in dirnames if d not in ("train", "test")]
    return None


def find_converted(root: str = "/kaggle/input", max_side: int | None = None,
                   max_depth: int = 6) -> str | None:
    """A dataset dir an earlier run already converted (a notebook output
    attached as input), recognised by its :data:`MARKER` file."""
    if not os.path.isdir(root):
        return None
    base = root.rstrip("/\\").count(os.sep)
    for dirpath, dirnames, files in os.walk(root):
        if dirpath.count(os.sep) - base >= max_depth:
            dirnames[:] = []
        if MARKER in files:
            with open(os.path.join(dirpath, MARKER), encoding="utf-8") as fh:
                meta = json.load(fh)
            if max_side is None or meta.get("max_side") == max_side:
                return dirpath
        dirnames[:] = [d for d in dirnames if d not in ("train", "test")]
    return None


#: Written next to the adapter by the training notebook: which images it saw.
IMAGE_SOURCE = "image_source.json"


def write_image_source(adapter_dir: str, use_dicom: bool,
                       max_side: int | None, dataset_dir: str) -> str:
    """Record which images a run trains on, so inference can use the same."""
    os.makedirs(adapter_dir, exist_ok=True)
    path = os.path.join(adapter_dir, IMAGE_SOURCE)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"use_dicom": bool(use_dicom),
                   "max_side": max_side if use_dicom else 224,
                   "dataset_dir": dataset_dir}, fh, indent=1)
    return path


def read_image_source(adapter_path: str | None, levels: int = 2) -> dict | None:
    """:data:`IMAGE_SOURCE` of an adapter, looked up from the adapter itself
    or a ``checkpoint-N`` inside the run. ``None``: an adapter from before
    this file existed, i.e. trained on the 224 px bundle."""
    path = adapter_path
    for _ in range(levels + 1):
        if not path:
            return None
        hit = os.path.join(path, IMAGE_SOURCE)
        if os.path.isfile(hit):
            with open(hit, encoding="utf-8") as fh:
                return json.load(fh)
        path = os.path.dirname(path.rstrip("/\\"))
    return None


def pick_images_root(roots: list[str]) -> str:
    """Of the inputs holding ``dataset/train_data/train``, the 224 px bundle
    rather than a converted DICOM set; the DICOM set is chosen explicitly by
    ``USE_DICOM``. Falls back to the first root when that is all there is."""
    plain = [r for r in roots
             if not os.path.exists(os.path.join(r, "dataset", MARKER))]
    return (plain or roots)[0]


def target_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    """Keep the aspect ratio; shrink so the long side is ``max_side``, never
    enlarge."""
    scale = min(1.0, max_side / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def dicom_size(path: str) -> tuple[int, int]:
    """``(width, height)`` from the header alone, without decoding pixels."""
    import pydicom
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    return int(ds.Columns), int(ds.Rows)


def dicom_to_png(src: str, dst: str, max_side: int) -> tuple[int, int, int, int]:
    """Decode one DICOM to an 8-bit grayscale PNG.

    Applies the VOI LUT / windowing stored in the file, inverts MONOCHROME1 so
    bone is always bright, stretches to 0-255 and resizes with Lanczos.
    Returns ``(width, height, out_width, out_height)``.
    """
    import numpy as np
    import pydicom
    from PIL import Image
    try:                                    # pydicom >= 3
        from pydicom.pixels import apply_voi_lut
    except ImportError:                     # pydicom 2.x
        from pydicom.pixel_data_handlers.util import apply_voi_lut

    ds = pydicom.dcmread(src)
    arr = ds.pixel_array
    try:
        arr = apply_voi_lut(arr, ds)
    except Exception:                       # no usable LUT: raw values
        pass
    arr = arr.astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() - arr
    arr -= arr.min()
    arr /= max(float(arr.max()), 1e-6)
    img = Image.fromarray((arr * 255).astype(np.uint8))
    height, width = arr.shape[:2]
    tw, th = target_size(width, height, max_side)
    if (tw, th) != (width, height):
        img = img.resize((tw, th), Image.LANCZOS)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    img.save(tmp, format="PNG")
    os.replace(tmp, dst)                    # a cut session leaves no half file
    return width, height, tw, th


def _convert(job: tuple[str, str, str, int]) -> tuple[str, tuple | None, str]:
    iid, src, dst, max_side = job
    try:
        if os.path.exists(dst):
            from PIL import Image
            w, h = dicom_size(src)
            with Image.open(dst) as im:
                return iid, (w, h, *im.size), ""
        return iid, dicom_to_png(src, dst, max_side), ""
    except Exception as exc:                # reported, not fatal per image
        return iid, None, f"{type(exc).__name__}: {exc}"


def write_factors(path: str, sizes: dict[str, tuple[int, int, int, int]]) -> None:
    """``resize_factors.csv`` in the layout :func:`vindr.read_resize_factors`
    reads."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(FACTORS_HEADER)
        for iid in sorted(sizes):
            ow, oh, tw, th = sizes[iid]
            w.writerow([iid, oh, ow, th, tw, th / oh, tw / ow])


def build_image_dir(comp_root: str, image_ids: Iterable[str], out_dir: str,
                    max_side: int = 1024, workers: int = 4,
                    expected: dict[str, tuple[int, int]] | None = None,
                    convert: Callable = _convert, log=print) -> dict:
    """Convert ``image_ids`` into ``out_dir/train_data/train/<id>.png``.

    Re-running skips PNGs already written, so a cut session resumes.
    ``expected`` maps image id -> ``(width, height)`` the dataset was built
    with; any DICOM of another size is reported, since its boxes would no
    longer line up. Returns a summary; raises when images fail or mismatch.
    """
    ids = sorted(set(image_ids))
    img_dir = os.path.join(out_dir, "train_data", "train")
    os.makedirs(img_dir, exist_ok=True)
    jobs = [(i, os.path.join(comp_root, "train", f"{i}.dicom"),
             os.path.join(img_dir, f"{i}.png"), max_side) for i in ids]
    missing = [j[0] for j in jobs if not os.path.exists(j[1])]
    if missing:
        raise SystemExit(f"{len(missing)} image(s) are not in {comp_root}/train"
                         f", e.g. {missing[:3]}")

    sizes: dict[str, tuple[int, int, int, int]] = {}
    failed: dict[str, str] = {}
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            results = pool.imap_unordered(convert, jobs, chunksize=8)
            for k, (iid, size, err) in enumerate(results, 1):
                (sizes.__setitem__(iid, size) if size
                 else failed.__setitem__(iid, err))
                if k % 250 == 0 or k == len(jobs):
                    log(f"  {k}/{len(jobs)} images")
    else:
        for k, job in enumerate(jobs, 1):
            iid, size, err = convert(job)
            (sizes.__setitem__(iid, size) if size
             else failed.__setitem__(iid, err))
            if k % 250 == 0 or k == len(jobs):
                log(f"  {k}/{len(jobs)} images")

    mismatched = {i: (s[:2], expected[i]) for i, s in sizes.items()
                  if expected and i in expected
                  and tuple(s[:2]) != tuple(expected[i])}
    write_factors(os.path.join(img_dir, "resize_factors.csv"), sizes)
    summary = {"source": comp_root, "max_side": max_side,
               "n_images": len(sizes), "failed": failed,
               "size_mismatch": {k: [list(a), list(b)]
                                 for k, (a, b) in mismatched.items()}}
    with open(os.path.join(out_dir, MARKER), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    if failed:
        first = next(iter(failed.items()))
        raise SystemExit(f"{len(failed)} DICOM(s) failed to decode, e.g. "
                         f"{first[0]}: {first[1]}")
    if mismatched:
        raise SystemExit(f"{len(mismatched)} DICOM(s) differ in size from the "
                         f"built dataset, e.g. {next(iter(mismatched.items()))}"
                         " -- the boxes would not line up")
    return summary
