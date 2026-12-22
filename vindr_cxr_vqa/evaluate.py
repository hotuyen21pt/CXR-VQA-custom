"""Scoring for Tables 4, 5 and 6 of arXiv:2511.00504v2.

Consumes a predictions JSONL -- one ``{"sample_id", "image_id", "prediction"}``
object per QA pair -- and reports

* **Table 4**  VQA, scored per question: the yes/no of Yes_No / Is_there
  questions, the asked finding for the open ones. Accuracy, Precision,
  Recall, F1, split into ``binary`` and ``open``
* **Table 4, headline** (``vqa_boxed``)  Section 3.2's text-based lesion
  classification: per image, the pathologies any answer names against every
  pathology boxed on it, micro-averaged over image x 14 classes, so
  precision and recall share one ground truth (the one Tables 5 and 6 use).
  ``vqa_hybrid`` -- precision vs boxed, recall vs the asked lesions -- is
  kept for reference only: two frames, but the reading that reproduces the
  paper's F1, whose own counting the paper never states
* **Table 5**  bounding-box detection at IoU >= 0.3 as Section 3.2 states it:
  every box of an image against every radiologist box. Precision, Recall,
  F1, and mIoU over true positives only
* **Table 6**  per-image localization quality: share of images reaching
  IoU >= 0.5 ("good") and IoU >= 0.3 ("acceptable"), plus mean IoU over all
  predictions
* **Combined** (``grounding``)  per question: does the box hit THAT
  question's lesion, and is the question both answered right and grounded

Standard library only, so results can be scored anywhere the predictions land.

    python -m vindr_cxr_vqa.evaluate --pred outputs/preds_val.jsonl --split val
    python -m vindr_cxr_vqa.evaluate --oracle --split val   # pipeline self-test
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

from .boxes import (LOC_RE, Box, extract_locs, from_normalized, greedy_match,
                    iou, match_any)
from .config import load_config
from .constants import LOC_NORM_RANGE, PATHOLOGIES, PATHOLOGY_SYNONYMS
from .results import vqa_boxed, vqa_hybrid


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def mentioned(text: str) -> set[str]:
    """Which of the 14 pathologies a generated answer claims to see.

    Matching is on lowercase surface forms (``PATHOLOGY_SYNONYMS``).  A class
    is only credited when the sentence around it is not negated, so that
    "there is no pleural effusion" does not count as a positive prediction.
    """
    low = text.lower()
    found: set[str] = set()
    for cls in PATHOLOGIES:
        for form in PATHOLOGY_SYNONYMS[cls]:
            idx = low.find(form)
            while idx != -1:
                if not _negated(low, idx):
                    found.add(cls)
                    break
                idx = low.find(form, idx + 1)
            if cls in found:
                break
    return found


_NEGATIONS = ("no ", "not ", "without ", "absence of ", "absent ",
              "free of ", "rules out ", "negative for ", "no evidence of ")


def _negated(low: str, idx: int, window: int = 40) -> bool:
    """Whether a negation cue immediately precedes the mention."""
    start = max(0, idx - window)
    ctx = low[start:idx]
    # A clause boundary resets the scope of a negation.
    for sep in (".", ";", " but ", " however ", " although "):
        cut = ctx.rfind(sep)
        if cut != -1:
            ctx = ctx[cut + len(sep):]
    return any(cue in ctx for cue in _NEGATIONS)


def to_pixel_space(boxes: list[Box], img: dict, space: str) -> list[Box]:
    """Bring predicted boxes into original DICOM pixel space."""
    if space == "pixel":
        return boxes
    if space == "norm1000":
        return [from_normalized(b, img["width"], img["height"], LOC_NORM_RANGE)
                for b in boxes]
    if space == "resized":
        fx = img["resized_width"] / img["width"]
        fy = img["resized_height"] / img["height"]
        return [(b[0] / fx, b[1] / fy, b[2] / fx, b[3] / fy) for b in boxes]
    raise SystemExit(f"unknown prediction space: {space!r}")


# --------------------------------------------------------------------------
# Table 4 — VQA, scored question by question
# --------------------------------------------------------------------------
# Questions whose answer is a yes or a no. Everything else is "open": the
# answer has to name the finding the question is about.
BINARY_TYPES = ("Yes_No", "Is_there")

_YES = ("yes", "yeah", "yep", "correct", "true", "affirmative", "indeed")
_NO = ("no", "nope", "not", "false", "negative")


def finding_polarity(text: str, cls: str) -> bool | None:
    """Does ``text`` affirm ``cls`` (True), only deny it (False), or not say?"""
    low = text.lower()
    denied = False
    for form in PATHOLOGY_SYNONYMS.get(cls, (cls.lower(),)):
        idx = low.find(form)
        while idx != -1:
            if not _negated(low, idx):
                return True
            denied = True
            idx = low.find(form, idx + 1)
    return False if denied else None


def parse_yes_no(text: str, finding: str | None = None) -> bool | None:
    """Read the yes/no a free-text answer gives.

    The leading word decides when it is a yes or a no ("Yes, there is ...",
    "No, the lungs are clear"). An answer that skips it ("Cardiomegaly is
    present <loc_...>", "There is no pneumothorax") is read from how it
    speaks about the finding the question asked about. ``None`` means the
    answer commits to neither.
    """
    head = text.strip().lstrip("`'\"*-([ ").lower()
    word = ""
    for ch in head:
        if not ch.isalpha():
            break
        word += ch
    if word in _YES:
        return True
    if word in _NO:
        return False
    if finding:
        return finding_polarity(text, finding)
    return None


def eval_vqa(pred_by_sample: dict[str, str], records: list[dict],
             index: dict[str, dict]) -> dict:
    """Table 4, one decision per question rather than per image.

    * **Yes_No / Is_there** -- the yes/no in the prediction against the yes/no
      in the reference answer. A yes to a "yes" question is a TP, a yes to a
      "no" question a FP, a no (or no commitment) to a "yes" question a FN,
      and a no to a "no" question a TN. Naming other diseases in the same
      sentence no longer counts for or against anything.
    * **What / Where / Which / How_many** -- the question is about one
      finding, ``gt_finding``. Naming it (not negated) is a TP, leaving it out
      a FN. Each OTHER pathology the answer claims that a radiologist did not
      box anywhere on the image is a FP: a hallucination. Pathologies that
      really are on the image are not held against an answer that mentions
      them.

    ``accuracy`` is the share of questions answered correctly (binary: the
    right yes/no; open: the asked finding named). It is not the Accuracy of
    the paper's Table 4, whose column repeats its F1.
    """
    groups = {"binary": [0, 0, 0, 0], "open": [0, 0, 0, 0]}   # tp fp fn tn
    per_type: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # ok, n
    per_class: dict[str, list[int]] = {c: [0, 0, 0] for c in PATHOLOGIES}
    unparsed = 0
    n = 0
    correct_ids: set[str] = set()

    for r in records:
        sid = r["sample_id"]
        if sid not in pred_by_sample:
            continue
        n += 1
        text = pred_by_sample[sid] or ""
        cls = r["gt_finding"]
        qtype = r.get("type", "")
        if qtype in BINARY_TYPES:
            gt_yes = parse_yes_no(r["answer"], cls)
            gt_yes = True if gt_yes is None else gt_yes
            pred_yes = parse_yes_no(text, cls)
            unparsed += pred_yes is None
            pred_yes = bool(pred_yes)
            g = groups["binary"]
            if gt_yes and pred_yes:
                g[0] += 1
            elif pred_yes:
                g[1] += 1
            elif gt_yes:
                g[2] += 1
            else:
                g[3] += 1
            ok = pred_yes == gt_yes
            if cls in per_class:
                if gt_yes and pred_yes:
                    per_class[cls][0] += 1
                elif pred_yes:
                    per_class[cls][1] += 1
                elif gt_yes:
                    per_class[cls][2] += 1
        else:
            claimed = mentioned(text)
            on_image = {b["class_name"] for b in
                        index.get(r["image_id"], {}).get("boxes_raw", [])}
            on_image.add(cls)
            ok = cls in claimed
            hallucinated = claimed - on_image
            g = groups["open"]
            g[0 if ok else 2] += 1
            g[1] += len(hallucinated)
            if cls in per_class:
                per_class[cls][0 if ok else 2] += 1
            for h in hallucinated:
                per_class[h][1] += 1
        per_type[qtype][0] += ok
        per_type[qtype][1] += 1
        if ok:
            correct_ids.add(sid)

    def summary(tp, fp, fn, tn):
        p, rc, f = prf(tp, fp, fn)
        return {"precision": round(p, 4), "recall": round(rc, 4),
                "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn, "tn": tn}

    total = [sum(v) for v in zip(*groups.values())]
    n_ok = sum(ok for ok, _ in per_type.values())
    out = {
        "unit": "question",
        "n_questions": n,
        "accuracy": round(n_ok / n, 4) if n else 0.0,
        **summary(*total),
        "binary": {**summary(*groups["binary"]),
                   "n_unparsed": unparsed},
        "open": summary(*groups["open"]),
        "per_type_accuracy": {t: round(ok / k, 4) if k else 0.0
                              for t, (ok, k) in sorted(per_type.items())},
        "per_class": {c: dict(zip(("precision", "recall", "f1"),
                                  (round(v, 4) for v in prf(*per_class[c]))))
                      for c in PATHOLOGIES},
    }
    out["_correct_ids"] = correct_ids
    return out


def eval_vqa_lesion(pred_by_sample: dict[str, str],
                    records: list[dict]) -> dict:
    """Table 4, headline: text-based lesion classification, per question.

    Each question is about one lesion, ``gt_finding``; the prediction is
    every pathology the answer names (not negated). Naming the asked lesion
    is a TP, leaving it out a FN, and every OTHER pathology named is a FP.
    Precision and recall are two views of that one set of counts, summed
    over every question of the split (micro average); a question with no
    prediction is a FN. Of the readings with P and R in one frame of
    reference, this is the one closest to the paper's Table 4 -- whose own
    counting is unstated (see docs/PROTOCOL.md).
    """
    tp = fp = fn = 0
    per_type: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    per_class: dict[str, list[int]] = {c: [0, 0, 0] for c in PATHOLOGIES}
    n = 0
    for r in records:
        asked = r.get("gt_finding")
        if asked not in PATHOLOGIES:
            continue
        n += 1
        named = mentioned(pred_by_sample.get(r["sample_id"], "") or "")
        t = per_type[r.get("type", "?")]
        if asked in named:
            tp += 1; t[0] += 1; per_class[asked][0] += 1
        else:
            fn += 1; t[2] += 1; per_class[asked][2] += 1
        for other in named - {asked}:
            fp += 1; t[1] += 1; per_class[other][1] += 1
    p, rc, f = prf(tp, fp, fn)
    return {
        "unit": "question", "gt": "asked lesion", "n_questions": n,
        "precision": round(p, 4), "recall": round(rc, 4), "f1": round(f, 4),
        "tp": tp, "fp": fp, "fn": fn,
        "per_type": {k: {"tp": a, "fp": b, "fn": c,
                         **dict(zip(("precision", "recall", "f1"),
                                    (round(x, 4) for x in prf(a, b, c))))}
                     for k, (a, b, c) in sorted(per_type.items())},
        "per_class": {c: dict(zip(("precision", "recall", "f1"),
                                  (round(x, 4) for x in prf(*per_class[c]))))
                      for c in PATHOLOGIES},
    }


def eval_vqa_image(preds_by_image: dict[str, list[str]],
                   index: dict[str, dict],
                   asked: dict[str, set[str]] | None = None) -> dict:
    """Table 4 as Section 3.2 words it: text-based lesion classification.

    Each image is one multi-label decision over the 14 pathologies. Ground
    truth is ``asked[image]``, the findings the image's questions are about,
    when given; otherwise every pathology a radiologist boxed on the image.
    The released QA asks about one finding per image while images carry 2-10
    boxed classes, so with the boxed reading even the reference answers
    reach a recall of only 0.29 -- the paper's 0.83 / 0.93 are only reachable
    with the asked reading, which is therefore the default in ``main``. The
    prediction is every pathology that ANY of the image's answers claims
    (not negated). Each (image, pathology) pair is then TP, FP, FN or TN,
    micro-averaged over all images. Whether a single question was answered
    right does not enter: an answer that names a disease the image lacks is
    a FP whatever it was asked, and a boxed disease no answer names is a FN.

    The paper prints the same value under Accuracy and F1 (0.558, 0.624);
    those are not equal in general, and its F1 is exactly 2PR/(P+R) of its
    printed P and R, so ``f1`` is the number to compare. ``accuracy`` here is
    the genuine (TP+TN)/total over all image-pathology decisions.
    """
    tp = fp = fn = tn = 0
    per_class: dict[str, list[int]] = {c: [0, 0, 0] for c in PATHOLOGIES}
    n_images = 0
    for iid, texts in preds_by_image.items():
        img = index.get(iid)
        if img is None:
            continue
        n_images += 1
        if asked is not None:
            gt = asked.get(iid, set()) & set(PATHOLOGIES)
        else:
            gt = {b["class_name"] for b in img.get("boxes_raw", [])} \
                & set(PATHOLOGIES)
        pred = set().union(*(mentioned(t) for t in texts)) if texts else set()
        for cls in PATHOLOGIES:
            g, p = cls in gt, cls in pred
            if g and p:
                tp += 1
                per_class[cls][0] += 1
            elif p:
                fp += 1
                per_class[cls][1] += 1
            elif g:
                fn += 1
                per_class[cls][2] += 1
            else:
                tn += 1
    p, r, f = prf(tp, fp, fn)
    total = tp + fp + fn + tn
    return {
        "unit": "image",
        "gt": "asked" if asked is not None else "boxed",
        "n_images": n_images,
        "accuracy": round((tp + tn) / total, 4) if total else 0.0,
        "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "per_class": {c: dict(zip(("precision", "recall", "f1"),
                                  (round(v, 4) for v in prf(*per_class[c]))))
                      for c in PATHOLOGIES},
    }


# --------------------------------------------------------------------------
# Per-question grounding and the combined score
# --------------------------------------------------------------------------
def eval_grounding(pred_by_sample: dict[str, str], records: list[dict],
                   index: dict[str, dict], thr: float, space: str,
                   box_key: str, vqa_correct: set[str]) -> dict:
    """Did the box in each answer land on the lesion THAT question asked about?

    Table 5 pools every box of an image against every radiologist box, so a
    question is never asked to point at its own lesion. Here each question is
    scored against its own reference box (``box_key``, the published or the
    repaired one):

    * ``hit_rate`` -- share of questions where some predicted box reaches
      IoU >= ``thr`` with that box. A question answered without a box misses.
    * ``mean_best_iou`` -- the best IoU per question, averaged (0 when no box).
    * ``grounded_accuracy`` -- the combined score: the question is answered
      correctly (as in :func:`eval_vqa`) AND its box hits. For a question
      whose correct answer is "no" there is no lesion to point at, so the
      answer must be right and carry no box at all.
    """
    n = hits = grounded = no_box = 0
    best_ious: list[float] = []
    per_type: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for r in records:
        sid = r["sample_id"]
        if sid not in pred_by_sample:
            continue
        img = index.get(r["image_id"])
        if img is None:
            continue
        n += 1
        text = pred_by_sample[sid] or ""
        preds = to_pixel_space(extract_locs(text), img, space)
        no_box += not preds
        gt_box = r[box_key]
        if isinstance(gt_box, str):
            gt_box = json.loads(gt_box)
        best = max((iou(p, gt_box) for p in preds), default=0.0)
        best_ious.append(best)
        hit = best >= thr

        negative = (r.get("type") in BINARY_TYPES
                    and parse_yes_no(r["answer"], r["gt_finding"]) is False)
        if negative:
            hit = not preds
        ok = sid in vqa_correct and hit

        hits += hit
        grounded += ok
        t = per_type[r.get("type", "")]
        t[0] += hit
        t[1] += ok
        t[2] += 1
    return {
        "iou_threshold": thr, "gt_box": box_key, "n_questions": n,
        "hit_rate": round(hits / n, 4) if n else 0.0,
        "mean_best_iou": round(sum(best_ious) / n, 4) if n else 0.0,
        "grounded_accuracy": round(grounded / n, 4) if n else 0.0,
        "questions_without_box": no_box,
        "per_type": {t: {"hit_rate": round(h / k, 4),
                         "grounded_accuracy": round(g / k, 4)}
                     for t, (h, g, k) in sorted(per_type.items())},
    }


# --------------------------------------------------------------------------
# Tables 5 and 6 — bounding-box detection and localization quality
# --------------------------------------------------------------------------
def eval_boxes(preds_by_image: dict[str, list[str]], index: dict[str, dict],
               thr: float, good: float, acceptable: float,
               space: str, match: str, gt_source: str) -> tuple[dict, dict]:
    """Table 5 (detection) and Table 6 (per-image localization).

    Under Section 3.2's matching (``match="any"``) a true positive is a
    PREDICTION that overlaps some ground-truth box and a false negative is a
    ground-truth box no prediction reached, so ``tp + fn`` is not the number
    of ground-truth boxes and ``tp + fp`` is the number of predictions only
    because every prediction is one or the other.  The box totals are
    therefore counted directly rather than inferred from the confusion
    counts; under ``match="greedy"`` they come out the same.
    """
    matcher = greedy_match if match == "greedy" else match_any
    tp = fp = fn = 0
    n_pred_boxes = n_gt_boxes = 0
    tp_ious: list[float] = []
    all_ious: list[float] = []
    n_good = n_acceptable = 0
    n_images = 0
    gt_key = "boxes_raw" if gt_source == "raw" else "boxes_fused"

    for iid, texts in preds_by_image.items():
        img = index.get(iid)
        if img is None:
            continue
        n_images += 1
        preds: list[Box] = []
        for t in texts:
            preds.extend(extract_locs(t))
        preds = to_pixel_space(preds, img, space)
        gts = [tuple(b["bbox_orig"]) for b in img[gt_key]]
        n_pred_boxes += len(preds)
        n_gt_boxes += len(gts)

        matches, unmatched_p, unmatched_g = matcher(preds, gts, thr)
        tp += len(matches)
        fp += len(unmatched_p)
        fn += len(unmatched_g)
        tp_ious.extend(v for *_, v in matches)

        # Table 6 is per-image and uses the best IoU each prediction achieves,
        # whether or not it survived matching.
        best_per_pred = [max((iou(p, g) for g in gts), default=0.0)
                         for p in preds]
        all_ious.extend(best_per_pred)
        top = max(best_per_pred, default=0.0)
        n_good += top >= good
        n_acceptable += top >= acceptable

    p, r, f = prf(tp, fp, fn)
    detection = {
        "iou_threshold": thr, "match": match, "gt_source": gt_source,
        "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
        "miou_tp": round(sum(tp_ious) / len(tp_ious), 4) if tp_ious else 0.0,
        "tp": tp, "fp": fp, "fn": fn,
        "n_predicted_boxes": n_pred_boxes, "n_gt_boxes": n_gt_boxes,
    }
    localization = {
        "n_images": n_images,
        f"iou_ge_{good}_pct": round(100 * n_good / n_images, 2) if n_images else 0.0,
        f"iou_ge_{acceptable}_pct": round(100 * n_acceptable / n_images, 2) if n_images else 0.0,
        "mean_iou_all_preds": round(sum(all_ious) / len(all_ious), 4) if all_ious else 0.0,
    }
    return detection, localization


# --------------------------------------------------------------------------
def diagnose_predictions(by_image: dict[str, list[str]]) -> dict:
    """Why the box metrics look the way they do.

    A detection score of zero has two very different causes: the model never
    emitted a ``<loc_...>`` span at all, or it emitted them in the wrong
    place. Only the second is a model failure; the first is a formatting
    failure, and the numbers mean nothing until it is fixed.
    """
    texts = [t for ts in by_image.values() for t in ts]
    with_loc = [t for t in texts if LOC_RE.search(t)]
    empty = [t for t in texts if not t.strip()]
    lengths = sorted(len(t.split()) for t in texts) or [0]
    return {
        "n_predictions": len(texts),
        "with_loc_span": len(with_loc),
        "with_loc_pct": round(100 * len(with_loc) / len(texts), 1) if texts else 0.0,
        "empty": len(empty),
        "median_words": lengths[len(lengths) // 2],
        "sample": next((t for t in texts if t.strip()), "")[:400],
    }


def load_predictions(path: str,
                     keep: set[str] | None = None) -> tuple[dict[str, list[str]], int]:
    """Group predictions by image, keeping only ``keep`` if given.

    Filtering matters because the test split is a subset of validation: one
    inference pass over ``val`` therefore already contains every ``test``
    prediction, and scoring the smaller split is just a matter of dropping the
    images that are not in it.

    Returns ``(by_image, n_dropped)``.
    """
    by_image: dict[str, list[str]] = defaultdict(list)
    dropped = 0
    for row in read_jsonl(path):
        iid = row["image_id"]
        if keep is not None and iid not in keep:
            dropped += 1
            continue
        by_image[iid].append(row.get("prediction") or row.get("answer") or "")
    return dict(by_image), dropped


def load_predictions_by_sample(path: str,
                               keep: set[str] | None = None) -> dict[str, str]:
    """One prediction per ``sample_id``, for the per-question scores."""
    out: dict[str, str] = {}
    for row in read_jsonl(path):
        sid = row.get("sample_id")
        if sid is None or (keep is not None and sid not in keep):
            continue
        out[sid] = row.get("prediction") or row.get("answer") or ""
    return out


def oracle_answers(records: list[dict], box_source: str) -> dict[str, str]:
    """The reference answer of every question, with its reference box.

    The published answer text is kept (so the yes/no and the finding are
    there) and the box the oracle should replay is appended, so that
    ``--box-source fixed`` replays the repaired box.
    """
    key = "gt_location" if box_source == "published" else "gt_location_fixed"
    return {r["sample_id"]: f"{LOC_RE.sub('', r['answer'])} {r['gt_finding']} "
                            f"{r[key]}"
            for r in records}


def oracle_predictions(records: list[dict], box_source: str) -> dict[str, list[str]]:
    """Feed the ground truth back in as if it were model output.

    A self-test: scoring the reference answers must yield a perfect VQA recall
    and a detection precision of 1.0, which is what proves the matching,
    coordinate conversion and text parsing are wired up correctly.
    """
    key = "gt_location" if box_source == "published" else "gt_location_fixed"
    by_image: dict[str, list[str]] = defaultdict(list)
    for r in records:
        by_image[r["image_id"]].append(f"{r['gt_finding']} {r[key]}")
    return dict(by_image)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--pred", help="predictions JSONL")
    ap.add_argument("--split", default="val", choices=("train", "val", "test"))
    ap.add_argument("--oracle", action="store_true",
                    help="score the ground truth as predictions (self-test)")
    ap.add_argument("--pred-space", default=None,
                    choices=("pixel", "norm1000", "resized"),
                    help="coordinate space of the predicted <loc_...> spans")
    ap.add_argument("--gt-source", default="raw", choices=("raw", "fused"),
                    help="raw reproduces the 5,471 boxes of Section 3.2")
    ap.add_argument("--match", default=None, choices=("greedy", "any"),
                    help="any (default) is Section 3.2 as published: a "
                         "prediction is a TP when it overlaps ANY ground-truth "
                         "box. greedy is the stricter one-to-one variant.")
    ap.add_argument("--box-source", default=None,
                    choices=("published", "fixed"),
                    help="which ground-truth box the oracle replays")
    ap.add_argument("--strict", action="store_true",
                    help="score images with no prediction as complete misses")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    pdir = cfg.paths.processed_dir
    records = read_jsonl(os.path.join(pdir, f"{args.split}.jsonl"))
    with open(os.path.join(pdir, "images.json"), encoding="utf-8") as fh:
        index = json.load(fh)

    box_source = args.box_source or cfg.data.box_source
    # The combined score asks whether a box hits THE asked lesion, so it is
    # always scored against the repaired box: ~60% of published boxes belong
    # to another pathology, whatever box the model was trained on.
    box_key = "bbox_fixed_orig"
    if args.oracle:
        preds = oracle_predictions(records, box_source)
        by_sample = oracle_answers(records, box_source)
        space, tag = "pixel", f"oracle:{box_source}"
        covered = len(preds)
        split_ids = set(preds)
    else:
        if not args.pred:
            raise SystemExit("pass --pred <predictions.jsonl> or --oracle")
        split_ids = {r["image_id"] for r in records}
        sample_ids = {r["sample_id"] for r in records}
        by_sample = load_predictions_by_sample(args.pred, keep=sample_ids)
        if args.strict:
            by_sample |= {s: "" for s in sample_ids if s not in by_sample}
        elif len(by_sample) < len(sample_ids):
            print(f"[eval] NOTE: {len(sample_ids) - len(by_sample)} question(s) "
                  "have no prediction and are left out of the per-question "
                  "scores (use --strict to count them as wrong)")
        preds, dropped = load_predictions(args.pred, keep=split_ids)
        if dropped:
            print(f"[eval] ignored {dropped} prediction(s) outside the "
                  f"{args.split} split")
        covered = len(preds)
        if covered < len(split_ids):
            if args.strict:
                # Unpredicted images contribute their ground truth, so their
                # boxes and findings count as misses.
                preds |= {i: [] for i in split_ids if i not in preds}
                print(f"[eval] strict: {len(split_ids) - covered} unpredicted "
                      f"image(s) scored as complete misses")
            else:
                print(f"[eval] NOTE: scoring {covered} of {len(split_ids)} "
                      f"{args.split} images — the unpredicted ones are "
                      "excluded, not counted as misses (use --strict to "
                      "include them)")
        space = args.pred_space or (
            "norm1000" if cfg.data.loc_format == "norm1000" else "pixel")
        tag = os.path.basename(args.pred)

    match = args.match or cfg.eval.match
    vqa = eval_vqa(by_sample, records, index)
    correct = vqa.pop("_correct_ids")
    asked: dict[str, set[str]] = defaultdict(set)
    for r in records:
        asked[r["image_id"]].add(r["gt_finding"])
    vqa_img = eval_vqa_image(preds, index, asked)
    vqa_img["boxed_gt"] = {k: v for k, v in eval_vqa_image(preds, index).items()
                           if k not in ("per_class", "unit")}
    hyb = vqa_hybrid(vqa_img)
    boxed = vqa_boxed(vqa_img)
    lesion = eval_vqa_lesion(by_sample, records)
    det, loc = eval_boxes(
        preds, index, cfg.eval.iou_threshold, cfg.eval.good_localization_iou,
        cfg.eval.acceptable_localization_iou, space, match, args.gt_source)
    grd = eval_grounding(by_sample, records, index, cfg.eval.iou_threshold,
                         space, box_key, correct)

    diag = diagnose_predictions(preds)
    result = {"source": tag, "split": args.split, "pred_space": space,
              "coverage": {"scored_images": covered,
                           "split_images": len(split_ids),
                           "scored_questions": vqa["n_questions"],
                           "strict": bool(args.strict)},
              "format": diag,
              "vqa_lesion": lesion,
              "vqa": vqa, "vqa_image": vqa_img, "vqa_boxed": boxed,
              "vqa_hybrid": hyb,
              "detection": det,
              "localization": loc, "grounding": grd}

    print(f"\n=== {tag}  (split={args.split}, space={space}, match={match}) ===")
    print(f"\nTable 4 -- VQA, per question (n={vqa['n_questions']})")
    print(f"  Accuracy {vqa['accuracy']:.3f}   Precision {vqa['precision']:.3f}"
          f"   Recall {vqa['recall']:.3f}   F1 {vqa['f1']:.3f}")
    b, o = vqa["binary"], vqa["open"]
    print(f"  yes/no questions   P {b['precision']:.3f}  R {b['recall']:.3f}  "
          f"F1 {b['f1']:.3f}   (tp {b['tp']} fp {b['fp']} fn {b['fn']} "
          f"tn {b['tn']}, {b['n_unparsed']} without a yes/no)")
    print(f"  open questions     P {o['precision']:.3f}  R {o['recall']:.3f}  "
          f"F1 {o['f1']:.3f}   (tp {o['tp']} fp {o['fp']} fn {o['fn']})")
    print(f"\nTable 4 -- VQA, text-based lesion classification per question "
          f"(n={lesion['n_questions']}; GT = the asked lesion)")
    print(f"  Precision {lesion['precision']:.3f}   Recall "
          f"{lesion['recall']:.3f}   F1 {lesion['f1']:.3f}   "
          f"(tp {lesion['tp']} fp {lesion['fp']} fn {lesion['fn']})")
    for t, v in lesion["per_type"].items():
        print(f"    {t:<9} P {v['precision']:.3f}  R {v['recall']:.3f}  "
              f"F1 {v['f1']:.3f}")
    print(f"  other readings -- per image vs boxed lesions (one frame): "
          f"P {boxed['precision']:.3f}  R {boxed['recall']:.3f}  "
          f"F1 {boxed['f1']:.3f}")
    print(f"                    mixed frames (P vs boxed, R vs asked; "
          f"reproduces the paper's numbers): P {hyb['precision']:.3f}  "
          f"R {hyb['recall']:.3f}  F1 {hyb['f1']:.3f}")
    print(f"\nTable 5 -- Bounding-box detection (IoU>={det['iou_threshold']}, "
          f"gt={args.gt_source})")
    print(f"  Precision {det['precision']:.3f}   Recall {det['recall']:.3f}"
          f"   F1 {det['f1']:.3f}   mIoU(TP) {det['miou_tp']:.3f}")
    print(f"  {det['n_predicted_boxes']} predicted vs {det['n_gt_boxes']} "
          f"ground-truth boxes")
    print(f"\nTable 6 -- Localization quality (per image, n={loc['n_images']})")
    for k, v in loc.items():
        if k.endswith("_pct"):
            print(f"  {k:<22} {v:.1f}")
    print(f"  mean IoU (all preds)   {loc['mean_iou_all_preds']:.3f}")

    print(f"\nCombined -- answer AND its own box (IoU>={grd['iou_threshold']}, "
          f"gt={grd['gt_box']}, n={grd['n_questions']})")
    print(f"  box hit rate {grd['hit_rate']:.3f}   mean best IoU "
          f"{grd['mean_best_iou']:.3f}   grounded accuracy "
          f"{grd['grounded_accuracy']:.3f}")
    for t, v in grd["per_type"].items():
        print(f"    {t:<9} answer {vqa['per_type_accuracy'].get(t, 0):.3f}   "
              f"box {v['hit_rate']:.3f}   both {v['grounded_accuracy']:.3f}")

    print(f"\nOutput format: {diag['with_loc_span']}/{diag['n_predictions']} "
          f"predictions contain a <loc_...> span ({diag['with_loc_pct']}%), "
          f"median {diag['median_words']} words")
    if diag["with_loc_pct"] < 1.0:
        # Without a single span there is nothing to localize, so Tables 5 and
        # 6 are measuring the prompt, not the model.
        print("  WARNING: essentially no boxes were emitted, so the detection "
              "and localization numbers above are vacuous rather than poor.")
        print(f"  A sample prediction: {diag['sample']!r}")

    out = args.out or os.path.join(
        cfg.paths.output_dir,
        f"eval_{args.split}_{'oracle' if args.oracle else 'pred'}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"\n[eval] wrote {out}")


if __name__ == "__main__":
    main()
