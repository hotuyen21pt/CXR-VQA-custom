"""Turn two evaluation JSONs into the final Tables 4, 5 and 6.

Takes the baseline and fine-tuned scores produced by
:mod:`vindr_cxr_vqa.evaluate` and renders them side by side, with the published
numbers alongside for reference.

    python -m vindr_cxr_vqa.results \
        --base outputs/eval_test_base.json \
        --ft   outputs/eval_test_ft.json

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os

#: Tables 4 and 5 of arXiv:2511.00504v2, measured on 659 validation images.
PAPER = {
    "vqa": {
        "Pretrained": {"accuracy": 0.558, "precision": 0.421,
                       "recall": 0.827, "f1": 0.558},
        "Fine-tuned": {"accuracy": 0.624, "precision": 0.471,
                       "recall": 0.926, "f1": 0.624},
    },
    "detection": {
        "Pretrained": {"precision": 0.096, "recall": 0.068,
                       "f1": 0.070, "miou_tp": 0.036},
        "Fine-tuned": {"precision": 0.120, "recall": 0.090,
                       "f1": 0.103, "miou_tp": 0.615},
    },
    "localization": {
        "Pretrained": {"iou_ge_0.5_pct": 1.1, "iou_ge_0.3_pct": 8.5,
                       "mean_iou_all_preds": 0.036},
        "Fine-tuned": {"iou_ge_0.5_pct": 22.8, "iou_ge_0.3_pct": 48.6,
                       "mean_iou_all_preds": 0.133},
    },
}
# The paper's Table 4 counts lesions named per image, which is what the
# scorer's ``vqa_image`` block computes; its per-question ``vqa`` block
# measures something else and is not set against these numbers.
PAPER["vqa_image"] = PAPER["vqa"]
PAPER["vqa_hybrid"] = PAPER["vqa"]
PAPER["vqa_boxed"] = PAPER["vqa"]
PAPER["vqa_lesion"] = PAPER["vqa"]


def vqa_boxed(vqa_image: dict | None) -> dict | None:
    """Table 4 with precision and recall in ONE frame of reference.

    Per image, the ground truth is every pathology a radiologist boxed and
    the prediction every pathology the image's answers name: a named lesion
    that is boxed is a TP, one that is not is a FP, a boxed one no answer
    names is a FN. Precision and recall are then two views of the same
    TP/FP/FN, the same frame Tables 5 and 6 use (every boxed lesion), and
    this is the headline Table 4. The paper's own counting is unstated.
    """
    vb = (vqa_image or {}).get("boxed_gt")
    if not vb or "tp" not in vb:
        return None
    out = {k: v for k, v in vb.items() if k != "per_class"}
    out["gt"] = "boxed"
    out.setdefault("n_images", vqa_image.get("n_images"))
    return out


def vqa_hybrid(vqa_image: dict | None) -> dict | None:
    """Table 4 under the protocol inferred from the paper's numbers.

    The paper does not say what its Table 4 counts as ground truth. Of the
    readings tried, only this one reproduces its F1 (0.621 vs 0.624 on val):

    * **precision** against every pathology boxed on the image -- naming a
      lesion that is really there is not an error, asked about or not;
    * **recall** against the findings the image's questions ask about -- a
      boxed lesion no question mentions cannot be missed.

    Both counts come from ``vqa_image`` (asked) and its ``boxed_gt``, so this
    also scores eval JSONs written before the hybrid existed. An inference,
    not the paper's stated protocol.
    """
    vb = (vqa_image or {}).get("boxed_gt")
    if not vqa_image or not vb or "tp" not in vqa_image or "tp" not in vb:
        return None
    tp_b, fp_b = vb["tp"], vb["fp"]
    tp_a, fn_a = vqa_image["tp"], vqa_image["fn"]
    p = tp_b / (tp_b + fp_b) if tp_b + fp_b else 0.0
    r = tp_a / (tp_a + fn_a) if tp_a + fn_a else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"gt": "precision vs boxed, recall vs asked",
            "n_images": vqa_image.get("n_images"),
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp_boxed": tp_b, "fp_boxed": fp_b, "tp_asked": tp_a,
            "fn_asked": fn_a}


def with_hybrid(res: dict | None) -> dict | None:
    """``res`` with ``vqa_boxed`` and ``vqa_hybrid`` filled in when they can
    be derived (eval JSONs written before they existed)."""
    for key, fn in (("vqa_boxed", vqa_boxed), ("vqa_hybrid", vqa_hybrid)):
        if res and not res.get(key):
            v = fn(res.get("vqa_image"))
            if v:
                res = {**res, key: v}
    return res


TABLES = (
    ("Table 4 — VQA, text-based lesion classification per question; P and "
     "R both against the asked lesion (headline)", "vqa_lesion",
     (("precision", "Prec."), ("recall", "Recall"), ("f1", "F1"))),
    ("Table 4 (reference only) — mixed frames: P vs boxed, R vs asked; "
     "reproduces the paper's numbers", "vqa_hybrid",
     (("precision", "Prec."), ("recall", "Recall"), ("f1", "F1"))),
    ("Table 5 — Bounding-box detection (IoU >= 0.3)", "detection",
     (("precision", "Prec."), ("recall", "Recall"),
      ("f1", "F1"), ("miou_tp", "mIoU (TP)"))),
    ("Table 6 — Localization quality (per image)", "localization",
     (("iou_ge_0.5_pct", "IoU>=0.5 (%)"),
      ("iou_ge_0.3_pct", "IoU>=0.3 (%)"),
      ("mean_iou_all_preds", "Mean IoU"))),
)


def _load(path: str | None) -> dict | None:
    if not path or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _fmt(value, key: str) -> str:
    if value is None:
        return "—"
    return f"{value:.1f}" if key.endswith("_pct") else f"{value:.3f}"


def render(base: dict | None, ft: dict | None, split: str) -> str:
    base, ft = with_hybrid(base), with_hybrid(ft)
    runs = [("Pretrained", base), ("Fine-tuned", ft)]
    meta = ft or base or {}
    n_images = meta.get("localization", {}).get("n_images", "?")

    out = [f"# VinDr-CXR-VQA — results on the {split} split", "",
           f"Scored over {n_images} images "
           f"(`{meta.get('source', '?')}`, coordinate space "
           f"`{meta.get('pred_space', '?')}`).", "",
           "Paper columns are from arXiv:2511.00504v2, which reports on its "
           "659-image validation split — comparable in protocol, not in "
           "sample.", ""]

    for title, section, cols in TABLES:
        out += [f"## {title}", "",
                "| Model | " + " | ".join(label for _, label in cols)
                + " | " + " | ".join(f"{label} (paper)" for _, label in cols)
                + " |",
                "| --- " * (1 + 2 * len(cols)) + "|"]
        for name, res in runs:
            got = [_fmt(((res or {}).get(section) or {}).get(k), k)
                   for k, _ in cols]
            want = [_fmt(PAPER[section][name].get(k), k) for k, _ in cols]
            out.append(f"| {name} | " + " | ".join(got) + " | "
                       + " | ".join(want) + " |")
        if base and ft:
            deltas = []
            for k, _ in cols:
                b = (base.get(section) or {}).get(k)
                f = (ft.get(section) or {}).get(k)
                deltas.append("—" if b is None or f is None
                              else f"{f - b:+.3f}" if not k.endswith("_pct")
                              else f"{f - b:+.1f}")
            out.append("| **Δ** | " + " | ".join(deltas) + " | "
                       + " | ".join("" for _ in cols) + " |")
        out.append("")

    for section, label in (("vqa_lesion", "per question, headline"),
                           ("vqa_hybrid", "mixed frames, reference")):
        if base and ft and base.get(section) and ft.get(section):
            b, f = base[section]["f1"], ft[section]["f1"]
            rel = 100 * (f - b) / b if b else 0.0
            out += [f"**VQA F1 ({label}): {b:.3f} -> {f:.3f} ({rel:+.1f}%).** "
                    f"The paper reports 0.558 -> 0.624 (+11.8%).", ""]
    if (ft or base or {}).get("vqa_hybrid"):
        out += ["Table 4 headline: each question is about one lesion; naming "
                "it is a TP, missing it a FN, naming any other pathology a "
                "FP, so precision and recall share one set of counts. The "
                "paper does not state its counting; the mixed-frame row is "
                "the reading that reproduces its numbers and is shown only "
                "to set them side by side. Tables 5 and 6 follow Section "
                "3.2 word for word. See docs/PROTOCOL.md.", ""]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", help="eval JSON for the zero-shot baseline")
    ap.add_argument("--ft", help="eval JSON for the fine-tuned model")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base, ft = _load(args.base), _load(args.ft)
    if base is None and ft is None:
        raise SystemExit("pass --base and/or --ft with existing eval JSONs")
    if base is None:
        print(f"[results] no baseline at {args.base}; reporting fine-tuned only")
    if ft is None:
        print(f"[results] no fine-tuned run at {args.ft}; baseline only")

    text = render(base, ft, args.split)
    print("\n" + text)

    out = args.out or os.path.join("outputs", f"results_{args.split}.md")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"[results] wrote {out}")


if __name__ == "__main__":
    main()
