"""Generate notebooks/kaggle_dicom_subset.ipynb.

A CPU-only Kaggle notebook that takes the 4,394 images of the VQA release out
of the attached competition "vinbigdata-chest-xray-abnormalities-detection"
(DICOM, ~200 GB, mounted -- never downloaded), writes them as full-resolution
PNGs, and leaves them in /kaggle/working so the output can become a personal
Dataset. The train and inference notebooks find that Dataset by itself
(``USE_DICOM = True``) and skip the conversion.

    python scripts/make_dicom_notebook.py
"""

from __future__ import annotations

import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "notebooks", "kaggle_dicom_subset.ipynb")

MD_INTRO = """\
# VinDr-CXR-VQA — full-resolution images from the original DICOMs

The VQA release uses 4,394 of VinDr-CXR's training X-rays. This notebook takes
exactly those out of the competition data, converts them to PNG at full
resolution, and saves them as **your own Kaggle Dataset** (~3-4 GB) — so the
train and inference notebooks never touch the 200 GB competition again.

**Settings (right-hand panel)**
* **Accelerator: None** — this is CPU work; do not spend GPU quota on it.
* **Internet**: not needed.

**Inputs (*Add Input*)**
1. *Competitions* → `vinbigdata-chest-xray-abnormalities-detection` — accept the
   competition rules once. It is mounted read-only: nothing is downloaded.
   (`kagglehub.competition_download` would try to fetch all ~200 GB.)
2. *Datasets* → your `vpa-code` dataset — for the code and the list of images.

**Then**
1. *Save Version → Save & Run All* (≈ 15-30 min).
2. Open the saved version → **Output** → **New Dataset** (name it e.g.
   `vindr-cxr-dicom-png`). Attaching this notebook's output directly as an
   input works too.
3. In the train / inference notebooks attach that dataset and keep
   `USE_DICOM = True`: they find it by its `DICOM_SOURCE.json` and reuse it."""

SETUP = '''\
import glob, json, multiprocessing, os, sys, time

INPUT = "/kaggle/input"

def first(pattern, what):
    hits = sorted(glob.glob(os.path.join(INPUT, "**", pattern), recursive=True),
                  key=len)
    if not hits:
        raise SystemExit(f"{what} not found under {INPUT} -- attach it "
                         "(see the first cell).")
    return hits[0]

CODE_ROOT = os.path.dirname(os.path.dirname(
    first("vindr_cxr_vqa/dicom_images.py", "vpa-code (vindr_cxr_vqa)")))
IMAGES_JSON = first("data/processed/images.json", "data/processed/images.json")
sys.path.insert(0, CODE_ROOT)

from vindr_cxr_vqa.dicom_images import (COMPETITION, MARKER, build_image_dir,
                                        find_competition_root)

COMP = find_competition_root(INPUT)
if COMP is None:
    raise SystemExit(f"Competition data not attached: Add Input -> "
                     f"Competitions -> {COMPETITION}")

with open(IMAGES_JSON, encoding="utf-8") as fh:
    BUILT = json.load(fh)
print("code       :", CODE_ROOT)
print("competition:", COMP, f"({len(os.listdir(os.path.join(COMP, 'train')))} DICOMs)")
print("VQA images :", len(BUILT))
print("CPUs       :", multiprocessing.cpu_count())'''

CONFIG = '''\
# ---------------------------------------------------------------------------
MAX_SIDE = 1024   # long side of the PNGs; MedGemma resizes to 896 x 896
N_IMAGES = None   # None = all 4,394 VQA images; a number = a quick trial run
# ---------------------------------------------------------------------------
OUT_ROOT = "/kaggle/working/vindr-cxr-dicom-png"
OUT_DIR  = os.path.join(OUT_ROOT, "dataset")

ids = sorted(BUILT)
if N_IMAGES:
    ids = ids[:N_IMAGES]
    print(f"TRIAL RUN: {len(ids)} images only -- set N_IMAGES = None for the "
          "dataset the notebooks need")
expected = {i: (BUILT[i]["width"], BUILT[i]["height"]) for i in ids}
print(f"{len(ids)} images -> {OUT_DIR}  (long side {MAX_SIDE})")'''

CONVERT = '''\
# Resumable: a re-run skips every PNG already written. Stops if a DICOM fails
# to decode or its size differs from the built dataset (boxes would shift).
t0 = time.time()
summary = build_image_dir(COMP, ids, OUT_DIR, MAX_SIDE,
                          workers=multiprocessing.cpu_count(),
                          expected=expected)
size = sum(os.path.getsize(os.path.join(dp, f))
           for dp, _, fs in os.walk(OUT_DIR) for f in fs)
print(f"\\n{summary['n_images']} PNGs, {size / 2**30:.2f} GB, "
      f"{(time.time() - t0) / 60:.1f} min")'''

MD_CHECK = """\
### Check

The radiologists' boxes drawn on a few converted images. They must sit on
the anatomy they name — if they are shifted or mirrored, do not publish."""

CHECK = '''\
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

picks = [i for i in ids if BUILT[i].get("boxes_raw")][:4]
fig, axes = plt.subplots(1, len(picks), figsize=(5 * len(picks), 5))
for ax, iid in zip(axes if len(picks) > 1 else [axes], picks):
    meta = BUILT[iid]
    img = Image.open(os.path.join(OUT_DIR, "train_data", "train", f"{iid}.png"))
    sx, sy = img.size[0] / meta["width"], img.size[1] / meta["height"]
    ax.imshow(img, cmap="gray")
    for b in meta["boxes_raw"]:
        x1, y1, x2, y2 = b["bbox_orig"]
        ax.add_patch(patches.Rectangle((x1 * sx, y1 * sy), (x2 - x1) * sx,
                                       (y2 - y1) * sy, fill=False,
                                       edgecolor="lime", linewidth=1.5))
        ax.text(x1 * sx, y1 * sy, b["class_name"], color="lime", fontsize=7)
    ax.set_title(f"{iid[:10]}...  {img.size[0]}x{img.size[1]}", fontsize=9)
    ax.axis("off")
plt.tight_layout()
plt.show()'''

PUBLISH = '''\
# Describe the folder so it is self-explanatory as a Dataset.
readme = f"""# VinDr-CXR-VQA images, full resolution

{summary['n_images']} chest X-rays used by the VinDr-CXR-VQA release
(huggingface.co/datasets/Dangindev/VinDR-CXR-VQA), converted from the DICOMs
of the Kaggle competition {COMPETITION}: VOI LUT applied, MONOCHROME1
inverted, 8-bit PNG, long side {MAX_SIDE} px, aspect ratio kept.

Layout matches the VinDr-CXR-VQA pipeline:
  dataset/train_data/train/<image_id>.png
  dataset/train_data/train/resize_factors.csv   original and PNG sizes
  dataset/{MARKER}                       how it was made

Use under the VinDr-CXR / competition data licence.
"""
with open(os.path.join(OUT_ROOT, "README.md"), "w", encoding="utf-8") as fh:
    fh.write(readme)

for dp, _, fs in os.walk(OUT_ROOT):
    pngs = sum(f.endswith(".png") for f in fs)
    rest = [f for f in fs if not f.endswith(".png")]
    print(dp.replace(OUT_ROOT, "vindr-cxr-dicom-png"),
          f"[{pngs} png]" if pngs else "", rest)
print("\\nNext: Save Version -> Save & Run All, then Output -> New Dataset.")'''


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": text.splitlines(keepends=True)}


def build() -> dict:
    cells = [md(MD_INTRO), md("## 1. Inputs"), code(SETUP),
             md("## 2. What to convert"), code(CONFIG),
             md("## 3. Convert"), code(CONVERT),
             md(MD_CHECK), code(CHECK),
             md("## 4. Save as a Dataset"), code(PUBLISH)]
    return {
        "cells": cells,
        # No "kaggle" metadata block: importing one resets the inputs the user
        # attached (same reason as the train notebook).
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(build(), fh, indent=1, ensure_ascii=False)
    print(f"wrote {OUT}")
