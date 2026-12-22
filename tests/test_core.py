"""Tests for the parts that run without a GPU."""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vindr_cxr_vqa import boxes, vindr  # noqa: E402
from vindr_cxr_vqa.build_dataset import make_splits, repair_box  # noqa: E402
from vindr_cxr_vqa.config import Config, _mini_yaml  # noqa: E402
from vindr_cxr_vqa.evaluate import mentioned, prf  # noqa: E402
from vindr_cxr_vqa.prompts import build_target  # noqa: E402


# --------------------------------------------------------------------------
# <loc_...> parsing and coordinate spaces
# --------------------------------------------------------------------------
def test_parse_and_format_round_trip():
    assert boxes.parse_loc("<loc_691_1375_1653_1831>") == (691, 1375, 1653, 1831)
    assert boxes.format_loc((691, 1375, 1653, 1831)) == "<loc_691_1375_1653_1831>"
    assert boxes.format_loc((1, 2, 3, 4), width=3) == "<loc_001_002_003_004>"


def test_parse_rejects_malformed():
    assert boxes.parse_loc("<loc_1_2_3>") is None
    assert boxes.parse_loc("not a loc") is None


def test_extract_locs_finds_every_span():
    text = "A <loc_1_2_3_4> and B <loc_5_6_7_8>."
    assert boxes.extract_locs(text) == [(1, 2, 3, 4), (5, 6, 7, 8)]


def test_normalized_round_trip_is_tight():
    box, w, h = (691, 1375, 1653, 1831), 2084, 2048
    back = boxes.from_normalized(boxes.to_normalized(box, w, h), w, h)
    # One normalised step is ~2 px at this resolution.
    assert max(abs(a - b) for a, b in zip(box, back)) <= 3


def test_normalized_is_clamped_to_range():
    out = boxes.to_normalized((-10, -10, 5000, 5000), 2000, 2000)
    assert all(0 <= v <= 999 for v in out)


def test_to_resized_uses_both_factors():
    assert boxes.to_resized((100, 200, 300, 400), 0.1, 0.5) == (10, 100, 30, 200)


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def test_iou_identity_and_disjoint():
    b = (0, 0, 10, 10)
    assert boxes.iou(b, b) == pytest.approx(1.0)
    assert boxes.iou(b, (20, 20, 30, 30)) == 0.0


def test_iou_half_overlap():
    assert boxes.iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_greedy_match_is_one_to_one():
    # Two predictions both overlap the same gt box; only one may claim it.
    preds = [(0, 0, 10, 10), (1, 1, 11, 11)]
    gts = [(0, 0, 10, 10)]
    matches, unmatched_p, unmatched_g = boxes.greedy_match(preds, gts, 0.3)
    assert len(matches) == 1
    assert unmatched_p == [1]
    assert unmatched_g == []


def test_match_any_lets_both_predictions_count():
    preds = [(0, 0, 10, 10), (1, 1, 11, 11)]
    gts = [(0, 0, 10, 10)]
    matches, unmatched_p, _ = boxes.match_any(preds, gts, 0.3)
    assert len(matches) == 2 and unmatched_p == []


def test_match_any_credits_every_overlapped_gt_not_just_the_best_one():
    # Section 3.2 calls a ground-truth box a false negative only when it was
    # MISSED. One prediction covers both lesions past the threshold, so
    # neither is missed -- even though only the better overlap is reported as
    # this prediction's match.
    preds = [(0, 0, 10, 10)]
    gts = [(0, 0, 10, 10), (0, 0, 9, 10)]       # IoU 1.0 and 0.9
    matches, unmatched_p, unmatched_g = boxes.match_any(preds, gts, 0.3)
    assert [j for _, j, _ in matches] == [0]
    assert unmatched_p == [] and unmatched_g == []


def test_greedy_match_respects_threshold():
    matches, unmatched_p, unmatched_g = boxes.greedy_match(
        [(0, 0, 10, 10)], [(9, 9, 19, 19)], 0.3)
    assert matches == [] and unmatched_p == [0] and unmatched_g == [0]


def test_to_canvas_scales_pixel_boxes():
    # A 2000x1000 image drawn onto a 200x100 canvas: everything shrinks 10x.
    out = boxes.to_canvas((100, 200, 300, 400), "pixel", 2000, 1000, 200, 100)
    assert out == pytest.approx((10, 20, 30, 40))


def test_to_canvas_converts_normalized_boxes_first():
    # 0-999 maps across the whole canvas regardless of the source resolution.
    out = boxes.to_canvas((0, 0, 999, 999), "norm1000", 2000, 1000, 224, 224)
    assert out == pytest.approx((0, 0, 224, 224), abs=0.5)


def test_to_canvas_puts_both_spaces_in_the_same_place():
    """A box and its normalized form must land on the same canvas pixels."""
    box, w, h = (691, 1375, 1653, 1831), 2084, 2048
    a = boxes.to_canvas(box, "pixel", w, h, 672, 672)
    b = boxes.to_canvas(boxes.to_normalized(box, w, h), "norm1000", w, h,
                        672, 672)
    assert max(abs(x - y) for x, y in zip(a, b)) < 1.0


def test_to_canvas_rejects_an_unknown_space():
    with pytest.raises(ValueError, match="unknown coordinate space"):
        boxes.to_canvas((0, 0, 1, 1), "cubits", 100, 100, 10, 10)


def test_union_and_mean_box():
    bs = [(0, 0, 10, 10), (10, 10, 20, 20)]
    assert boxes.union_box(bs) == (0, 0, 20, 20)
    assert boxes.mean_box(bs) == (5, 5, 15, 15)
    assert boxes.union_box([]) is None


# --------------------------------------------------------------------------
# consensus fusion
# --------------------------------------------------------------------------
def _rb(cls, rad, box):
    return vindr.RadBox("img", cls, rad, box)


def test_fuse_collapses_three_readings_of_one_lesion():
    fused = vindr.fuse_boxes([
        _rb("Cardiomegaly", "R1", (100, 100, 200, 200)),
        _rb("Cardiomegaly", "R2", (102, 98, 198, 202)),
        _rb("Cardiomegaly", "R3", (100, 100, 200, 200)),
    ])
    assert len(fused) == 1
    assert fused[0]["votes"] == 3
    assert fused[0]["bbox"] == pytest.approx((100.67, 99.33, 199.33, 200.67),
                                             abs=0.01)


def test_fuse_keeps_separate_lesions_apart():
    fused = vindr.fuse_boxes([
        _rb("Nodule/Mass", "R1", (0, 0, 10, 10)),
        _rb("Nodule/Mass", "R2", (500, 500, 510, 510)),
    ])
    assert len(fused) == 2


def test_fuse_never_merges_across_classes():
    fused = vindr.fuse_boxes([
        _rb("Cardiomegaly", "R1", (0, 0, 100, 100)),
        _rb("Aortic enlargement", "R2", (0, 0, 100, 100)),
    ])
    assert len(fused) == 2
    assert {f["class_name"] for f in fused} == {"Cardiomegaly",
                                                "Aortic enlargement"}


def test_majority_labels_needs_more_than_half():
    assert vindr.majority_labels([["A"], ["A"], ["B"]]) == ["A"]
    assert vindr.majority_labels([["A"], ["B"], ["C"]]) == []
    assert vindr.union_labels([["A"], ["B"]]) == ["A", "B"]


# --------------------------------------------------------------------------
# box repair
# --------------------------------------------------------------------------
def test_repair_keeps_a_box_that_is_already_correct():
    raw = [_rb("Cardiomegaly", "R1", (691, 1376, 1654, 1832))]
    fused = vindr.fuse_boxes(raw)
    box, method, ok = repair_box((691, 1375, 1653, 1831), "Cardiomegaly",
                                 raw, fused)
    assert ok and method == "published"
    assert box == (691, 1375, 1653, 1831)


def test_repair_swaps_in_the_right_class():
    raw = [_rb("Cardiomegaly", "R1", (10, 10, 100, 100)),
           _rb("Aortic enlargement", "R1", (500, 500, 600, 600))]
    fused = vindr.fuse_boxes(raw)
    # Published box is the aorta but the label says Cardiomegaly.
    box, method, ok = repair_box((500, 500, 600, 600), "Cardiomegaly",
                                 raw, fused)
    assert not ok and method == "consensus"
    assert box == pytest.approx((10, 10, 100, 100))


def test_repair_reports_unavailable_when_class_absent():
    raw = [_rb("Cardiomegaly", "R1", (10, 10, 100, 100))]
    box, method, ok = repair_box((10, 10, 100, 100), "Pneumothorax",
                                 raw, vindr.fuse_boxes(raw))
    assert method == "unavailable" and not ok
    assert box == (10, 10, 100, 100)


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------
class _FakeMeta:
    def __init__(self, cls):
        self.boxes = [_rb(cls, "R1", (0, 0, 1, 1))]


def test_splits_hit_the_paper_proportions_and_are_deterministic():
    metas = {f"img{i}": _FakeMeta("Cardiomegaly" if i % 3 else "Atelectasis")
             for i in range(4394)}
    ids = sorted(metas)
    a, ta = make_splits(metas, ids, 0.15, 300, 42, False)
    b, tb = make_splits(metas, ids, 0.15, 300, 42, False)
    assert a == b and ta == tb

    assert sum(1 for v in a.values() if v == "train") == 3735
    assert sum(1 for v in a.values() if v == "val") == 659
    assert len(ta) == 300
    # Test is drawn from validation unless disjoint_test is set.
    assert all(a[i] == "val" for i in ta)


def test_disjoint_test_moves_images_out_of_validation():
    metas = {f"img{i}": _FakeMeta("Cardiomegaly") for i in range(1000)}
    split, test_ids = make_splits(metas, sorted(metas), 0.15, 50, 7, True)
    assert all(split[i] == "test" for i in test_ids)
    assert sum(1 for v in split.values() if v == "val") == 150 - 50


def test_stratification_keeps_rare_classes_in_validation():
    metas = {f"c{i}": _FakeMeta("Cardiomegaly") for i in range(990)}
    metas |= {f"a{i}": _FakeMeta("Atelectasis") for i in range(10)}
    split, _ = make_splits(metas, sorted(metas), 0.15, 50, 42, False)
    rare_val = [i for i in metas if i.startswith("a") and split[i] == "val"]
    assert rare_val, "the rarest class must reach the validation split"


# --------------------------------------------------------------------------
# answer parsing
# --------------------------------------------------------------------------
def test_mentioned_finds_classes_and_synonyms():
    assert "Cardiomegaly" in mentioned("There is cardiomegaly.")
    assert "Cardiomegaly" in mentioned("The heart is enlarged: enlarged heart.")
    assert "Pleural effusion" in mentioned("A small effusion is seen.")


def test_mentioned_respects_negation():
    assert mentioned("There is no pleural effusion.") == set()
    assert mentioned("No evidence of pneumothorax.") == set()
    assert mentioned("Lungs are free of consolidation.") == set()


def test_negation_scope_stops_at_clause_boundary():
    out = mentioned("There is no pneumothorax. Cardiomegaly is present.")
    assert "Cardiomegaly" in out and "Pneumothorax" not in out


def test_prf_is_zero_without_predictions():
    assert prf(0, 0, 5) == (0.0, 0.0, 0.0)
    assert prf(5, 5, 0) == (0.5, 1.0, pytest.approx(2 / 3))


# --------------------------------------------------------------------------
# prompts
# --------------------------------------------------------------------------
def _record():
    return {
        "question": "Where is the Cardiomegaly?",
        "answer": "The Cardiomegaly is central <loc_691_1375_1653_1831>.",
        "reason": "Enlarged cardiac silhouette.",
        "gt_finding": "Cardiomegaly",
        "bbox_norm": [330, 442, 790, 589],
        "bbox_fixed_norm": [331, 443, 791, 590],
        "bbox_orig": [691, 1375, 1653, 1831],
        "bbox_fixed_orig": [692, 1376, 1654, 1832],
    }


def test_target_uses_the_configured_box_and_space():
    text, (lo, hi) = build_target(_record(), "fixed", "norm1000", False)
    assert text[lo:hi] == "<loc_331_443_791_590>"
    assert "1375" not in text, "the published pixel box must not leak through"


def test_target_span_offsets_are_exact_with_reason_appended():
    text, (lo, hi) = build_target(_record(), "published", "norm1000", True)
    assert text[lo:hi] == "<loc_330_442_790_589>"
    assert text.endswith("Enlarged cardiac silhouette.")


def test_target_pixel_format_matches_the_release():
    text, (lo, hi) = build_target(_record(), "published", "pixel", False)
    assert text[lo:hi] == "<loc_691_1375_1653_1831>"


def test_target_contains_exactly_one_loc_span():
    text, _ = build_target(_record(), "fixed", "norm1000", True)
    assert len(boxes.extract_locs(text)) == 1


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------
def test_mini_yaml_parses_nesting_and_scalars():
    cfg = Config(_mini_yaml("""
paths:
  dataset_dir: dataset   # trailing comment
  depth:
    inner: 3
train:
  lr: 2.0e-5
  epochs: 3
  flag: true
  modules: [a, b, c]
"""))
    assert cfg.paths.dataset_dir == "dataset"
    assert cfg.paths.depth.inner == 3
    assert cfg.train.lr == pytest.approx(2e-5)
    assert cfg.train.flag is True
    assert list(cfg.train.modules) == ["a", "b", "c"]


def test_config_raises_a_helpful_error_for_unknown_keys():
    with pytest.raises(AttributeError, match="available"):
        Config({"a": 1}).nope


def test_shipped_config_loads_and_matches_the_paper():
    from vindr_cxr_vqa.config import load_config
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cfg = load_config(os.path.join(root, "configs", "default.yaml"))
    assert cfg.lora.r == 16 and cfg.lora.alpha == 32
    assert cfg.lora.dropout == pytest.approx(0.1)
    assert float(cfg.train.lr) == pytest.approx(2e-5)
    assert cfg.train.batch_size * cfg.train.grad_accum == 16
    assert cfg.train.epochs == 3
    assert cfg.loss.lambda_bbox == pytest.approx(0.5)
    assert cfg.eval.iou_threshold == pytest.approx(0.3)
    # Section 3.2 scores a prediction against ANY overlapping box; one-to-one
    # matching is a stricter protocol than the one the paper published.
    assert cfg.eval.match == "any"
    # Checkpointing must be fully specified, or train.py cannot build its args.
    assert cfg.train.save_strategy in ("epoch", "steps")
    assert cfg.train.save_steps > 0
    assert cfg.train.save_total_limit >= 1


# --------------------------------------------------------------------------
# quantization selection
#
# modeling.py imports torch lazily, so the decision logic is testable on a
# machine with no GPU stack -- which is exactly where getting it wrong is
# easiest.
# --------------------------------------------------------------------------
from vindr_cxr_vqa import modeling  # noqa: E402


def test_no_quantization_when_not_requested():
    assert modeling.build_quantization_config(False) == (None, False)


def test_large_gpu_skips_4bit_when_bitsandbytes_is_missing(monkeypatch):
    """A 95 GB card does not need 4-bit, so a missing bitsandbytes is fine."""
    monkeypatch.setattr(modeling, "has_bitsandbytes", lambda: False)
    monkeypatch.setattr(modeling, "gpu_memory_gb", lambda: 95.0)
    assert modeling.build_quantization_config(True) == (None, False)


def test_small_gpu_without_bitsandbytes_fails_with_guidance(monkeypatch):
    monkeypatch.setattr(modeling, "has_bitsandbytes", lambda: False)
    monkeypatch.setattr(modeling, "gpu_memory_gb", lambda: 15.0)
    with pytest.raises(SystemExit, match="bitsandbytes"):
        modeling.build_quantization_config(True)


def test_the_floor_is_the_one_preflight_reports():
    """Both modules warn about the same threshold, so they must agree."""
    from vindr_cxr_vqa import preflight
    assert modeling.FP16_VRAM_FLOOR_GB == preflight.FP16_VRAM_FLOOR_GB


# --------------------------------------------------------------------------
# TrainingArguments compatibility
#
# transformers 5.15 removed warmup_ratio; the fake signatures below stand in
# for a 4.x and a 5.x install so the reconciliation is testable anywhere.
# --------------------------------------------------------------------------
def _transformers_4x(output_dir, learning_rate=0.0, warmup_ratio=0.0,
                     warmup_steps=0, fp16=False):
    pass


def _transformers_5x(output_dir, learning_rate=0.0, warmup_steps=0,
                     fp16=False):
    pass


def test_accepted_arguments_reads_the_signature():
    assert modeling.accepted_arguments(_transformers_5x) == {
        "output_dir", "learning_rate", "warmup_steps", "fp16"}


def test_a_catch_all_signature_means_anything_goes():
    assert modeling.accepted_arguments(lambda **kw: None) is None


def test_old_transformers_keeps_warmup_ratio():
    kwargs, notes = modeling.adapt_training_kwargs(
        {"output_dir": "o", "warmup_ratio": 0.03},
        modeling.accepted_arguments(_transformers_4x))
    assert kwargs == {"output_dir": "o", "warmup_ratio": 0.03}
    assert notes == []


def test_new_transformers_gets_the_ratio_as_warmup_steps():
    """5.15 folded the ratio into warmup_steps, which now takes a float."""
    kwargs, notes = modeling.adapt_training_kwargs(
        {"output_dir": "o", "warmup_ratio": 0.03},
        modeling.accepted_arguments(_transformers_5x))
    assert kwargs == {"output_dir": "o", "warmup_steps": 0.03}
    assert len(notes) == 1 and "warmup_steps=0.03" in notes[0]


def test_an_explicit_warmup_steps_is_not_overwritten():
    kwargs, _ = modeling.adapt_training_kwargs(
        {"warmup_ratio": 0.03, "warmup_steps": 100},
        modeling.accepted_arguments(_transformers_5x))
    assert kwargs == {"warmup_steps": 100}


def _gemma3_module_names() -> list[str]:
    """The module names LoRA has to choose between, as Gemma 3 spells them.

    Shapes and counts are MedGemma-4B's: a 34-layer language model and a
    27-layer siglip tower whose output projection is called out_proj, not
    o_proj -- which is why only q/k/v ever leaked into it.
    """
    names = []
    for i in range(34):
        p = f"language_model.model.layers.{i}"
        names += [f"{p}.self_attn.{n}" for n in
                  ("q_proj", "k_proj", "v_proj", "o_proj")]
        names += [f"{p}.mlp.{n}" for n in
                  ("gate_proj", "up_proj", "down_proj")]
    for i in range(27):
        p = f"vision_tower.vision_model.encoder.layers.{i}"
        names += [f"{p}.self_attn.{n}" for n in
                  ("q_proj", "k_proj", "v_proj", "out_proj")]
        names += [f"{p}.mlp.{n}" for n in ("fc1", "fc2")]
    names += ["multi_modal_projector.mm_input_projection_weight"]
    return names


SHIPPED_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj",
                   "gate_proj", "up_proj", "down_proj")


def test_lora_targets_skip_the_vision_tower():
    picked = modeling.language_side_targets(_gemma3_module_names(),
                                            SHIPPED_TARGETS)
    assert len(picked) == 34 * 7
    assert not any("vision_tower" in n or "multi_modal_projector" in n
                   for n in picked)


def test_the_bare_suffixes_would_have_caught_the_vision_tower():
    """Why the explicit list exists: peft's suffix match pulls in 81 extra."""
    leaked = modeling.language_side_targets(_gemma3_module_names(),
                                            SHIPPED_TARGETS, exclude=())
    assert len(leaked) - 34 * 7 == 27 * 3  # q/k/v of every siglip layer


def test_siglip_out_proj_is_not_mistaken_for_o_proj():
    picked = modeling.language_side_targets(
        _gemma3_module_names(), SHIPPED_TARGETS, exclude=())
    assert not any(n.endswith("out_proj") for n in picked)


def test_targets_are_full_paths_so_peft_cannot_re_expand_them():
    picked = modeling.language_side_targets(_gemma3_module_names(),
                                            SHIPPED_TARGETS)
    assert all(n.startswith("language_model.") and "." in n for n in picked)


def test_an_unknown_argument_is_dropped_loudly_instead_of_raising():
    kwargs, notes = modeling.adapt_training_kwargs(
        {"output_dir": "o", "tpu_num_cores": 8},
        modeling.accepted_arguments(_transformers_5x))
    assert kwargs == {"output_dir": "o"}
    assert len(notes) == 1 and "WARNING" in notes[0] and "tpu_num_cores" in notes[0]


# --------------------------------------------------------------------------
# final results rendering
# --------------------------------------------------------------------------
def _eval_json(f1: float, miou: float) -> dict:
    return {
        "source": "x", "split": "test", "pred_space": "norm1000",
        "vqa": {"accuracy": 0.9, "precision": 0.9, "recall": 0.9, "f1": 0.9},
        # Table 4's headline: per question, P and R vs the asked lesion.
        "vqa_image": {"accuracy": 0.5, "precision": 0.4, "recall": 0.8,
                      "f1": 0.3},
        "vqa_lesion": {"precision": 0.4, "recall": 0.5, "f1": f1},
        "detection": {"precision": 0.1, "recall": 0.07, "f1": 0.08,
                      "miou_tp": miou},
        "localization": {"n_images": 300, "iou_ge_0.5_pct": 20.0,
                         "iou_ge_0.3_pct": 45.0, "mean_iou_all_preds": 0.13},
    }


def test_results_renders_all_three_tables():
    from vindr_cxr_vqa.results import render
    out = render(_eval_json(0.55, 0.04), _eval_json(0.62, 0.61), "test")
    assert "Table 4" in out and "Table 5" in out and "Table 6" in out
    assert "Pretrained" in out and "Fine-tuned" in out


def test_results_reports_the_relative_f1_gain():
    from vindr_cxr_vqa.results import render
    out = render(_eval_json(0.50, 0.04), _eval_json(0.60, 0.61), "test")
    assert "0.500 -> 0.600 (+20.0%)" in out


def test_results_works_with_only_one_run():
    from vindr_cxr_vqa.results import render
    out = render(None, _eval_json(0.62, 0.61), "test")
    assert "Table 4" in out
    # The missing baseline renders as em dashes, not a crash.
    assert "—" in out
    assert "**Δ**" not in out, "no delta row without both runs"


def test_results_formats_percentages_and_scores_differently():
    from vindr_cxr_vqa.results import render
    out = render(_eval_json(0.5, 0.1), _eval_json(0.6, 0.2), "test")
    assert "| 20.0 |" in out, "percent columns keep one decimal"
    assert "0.600" in out, "score columns keep three decimals"


# --------------------------------------------------------------------------
# the built dataset, when it is present
# --------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(ROOT, "data", "processed")
needs_build = pytest.mark.skipif(
    not os.path.exists(os.path.join(PROCESSED, "val.jsonl")),
    reason="run python -m vindr_cxr_vqa.build_dataset first")


@needs_build
def test_built_splits_match_table_3():
    counts = {}
    for name in ("train", "val", "test"):
        with open(os.path.join(PROCESSED, f"{name}.jsonl"), encoding="utf-8") as fh:
            counts[name] = len({json.loads(l)["image_id"] for l in fh if l.strip()})
    assert counts == {"train": 3735, "val": 659, "test": 300}


@needs_build
def test_every_record_has_both_boxes_and_a_resolvable_image():
    from vindr_cxr_vqa.config import load_config
    cfg = load_config(os.path.join(ROOT, "configs", "default.yaml"))
    with open(os.path.join(PROCESSED, "val.jsonl"), encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    assert rows
    for r in rows[:200]:
        assert boxes.parse_loc(r["gt_location"]) is not None
        assert boxes.parse_loc(r["gt_location_fixed"]) is not None
        assert len(r["bbox_norm"]) == 4 and all(0 <= v <= 999 for v in r["bbox_norm"])
        assert os.path.exists(os.path.join(cfg.paths.dataset_dir, r["image_path"]))


@needs_build
def test_repaired_boxes_belong_to_their_finding():
    """Every repaired box must sit on a radiologist box of the right class."""
    with open(os.path.join(PROCESSED, "images.json"), encoding="utf-8") as fh:
        index = json.load(fh)
    with open(os.path.join(PROCESSED, "val.jsonl"), encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]

    checked = bad = 0
    for r in rows[:500]:
        if r["repair_method"] == "unavailable":
            continue
        same_class = [b["bbox_orig"] for b in index[r["image_id"]]["boxes_raw"]
                      if b["class_name"] == r["gt_finding"]]
        if not same_class:
            continue
        checked += 1
        if max(boxes.iou(r["bbox_fixed_orig"], g) for g in same_class) < 0.3:
            bad += 1
    assert checked > 0
    assert bad == 0, f"{bad}/{checked} repaired boxes miss their own class"


# --------------------------------------------------------------------------
# Table 5 -- detection scoring
# --------------------------------------------------------------------------
def _one_image_index(gt_boxes):
    return {"i": {"width": 100, "height": 100,
                  "boxes_raw": [{"class_name": "Cardiomegaly",
                                 "bbox_orig": list(b)} for b in gt_boxes]}}


def test_detection_follows_section_3_2_for_a_doubly_covered_lesion():
    from vindr_cxr_vqa.evaluate import eval_boxes
    # Two predictions land on the first lesion; nothing lands on the second.
    index = _one_image_index([(0, 0, 10, 10), (50, 50, 60, 60)])
    preds = {"i": ["<loc_0_0_10_10> and <loc_1_1_11_11>"]}
    det, _ = eval_boxes(preds, index, 0.3, 0.5, 0.3, "pixel", "any", "raw")
    # Both overlap a ground-truth box, so both are true positives, and only
    # the lesion nobody predicted is a false negative.
    assert (det["tp"], det["fp"], det["fn"]) == (2, 0, 1)


def test_detection_reports_the_boxes_that_exist_not_the_tally():
    from vindr_cxr_vqa.evaluate import eval_boxes
    index = _one_image_index([(0, 0, 10, 10), (50, 50, 60, 60)])
    preds = {"i": ["<loc_0_0_10_10> and <loc_1_1_11_11>"]}
    det, _ = eval_boxes(preds, index, 0.3, 0.5, 0.3, "pixel", "any", "raw")
    # tp + fn is 3 here, because TP counts predictions and FN counts ground
    # truth. The reported totals must stay the real counts.
    assert det["n_predicted_boxes"] == 2 and det["n_gt_boxes"] == 2


def test_greedy_is_stricter_than_the_published_protocol():
    from vindr_cxr_vqa.evaluate import eval_boxes
    index = _one_image_index([(0, 0, 10, 10), (50, 50, 60, 60)])
    preds = {"i": ["<loc_0_0_10_10> and <loc_1_1_11_11>"]}
    det, _ = eval_boxes(preds, index, 0.3, 0.5, 0.3, "pixel", "greedy", "raw")
    assert (det["tp"], det["fp"], det["fn"]) == (1, 1, 1)
    assert det["precision"] < 1.0        # the second prediction is punished


@needs_build
def test_replaying_the_answer_key_cannot_produce_a_false_positive():
    """The grader's own calibration check, on the real validation split.

    Every box the oracle emits is a radiologist's box, so under Section 3.2 --
    where a prediction is a true positive whenever it overlaps ANY ground-truth
    box -- not one of them can be a false positive. One-to-one matching scores
    the same answer key at precision 0.617, because the dataset asks several
    questions about the same lesion and the repeats lose the match; that is the
    protocol disagreeing with the data, not the data being wrong.
    """
    import json

    from vindr_cxr_vqa.evaluate import (eval_boxes, oracle_predictions,
                                        read_jsonl)
    with open(os.path.join(PROCESSED, "images.json"), encoding="utf-8") as fh:
        index = json.load(fh)
    records = read_jsonl(os.path.join(PROCESSED, "val.jsonl"))
    preds = oracle_predictions(records, "fixed")

    det, _ = eval_boxes(preds, index, 0.3, 0.5, 0.3, "pixel", "any", "raw")
    assert det["precision"] == 1.0, "the answer key scored against itself"
    assert det["fp"] == 0
    # Recall stays well under 1.0, and should: the questions only ask about
    # some of the lesions a radiologist drew.
    assert 0.3 < det["recall"] < 0.5


# --------------------------------------------------------------------------
# Table 4 per question, grounding per question, and the combined score
# --------------------------------------------------------------------------
def test_yes_no_is_read_from_the_answer_not_from_disease_names():
    from vindr_cxr_vqa.evaluate import parse_yes_no
    assert parse_yes_no("Yes, Pleural effusion <loc_1_2_3_4>") is True
    assert parse_yes_no("No, the lungs are clear.") is False
    assert parse_yes_no("`Yes`, cardiomegaly") is True
    # No leading word: decided by how the asked finding is spoken about.
    assert parse_yes_no("Cardiomegaly is present.", "Cardiomegaly") is True
    assert parse_yes_no("There is no pneumothorax.", "Pneumothorax") is False
    assert parse_yes_no("The heart looks fine.", "Pneumothorax") is None


def _qa(sid, qtype, answer, finding="Cardiomegaly", box=(0, 0, 10, 10)):
    return {"sample_id": sid, "image_id": "i", "type": qtype,
            "answer": answer, "gt_finding": finding,
            "bbox_fixed_orig": list(box)}


def test_vqa_scores_each_question_on_its_own_terms():
    from vindr_cxr_vqa.evaluate import eval_vqa
    index = _one_image_index([(0, 0, 10, 10)])
    records = [_qa("a", "Yes_No", "Yes, cardiomegaly"),
               _qa("b", "Is_there", "Yes, cardiomegaly"),
               _qa("c", "What", "Cardiomegaly"),
               _qa("d", "Where", "Cardiomegaly")]
    preds = {"a": "Yes.",                         # right, no name needed
             "b": "No, I see a pneumothorax.",    # wrong yes/no
             "c": "Cardiomegaly and a nodule.",   # right + 1 hallucination
             "d": "The lungs are clear."}         # asked finding missing
    v = eval_vqa(preds, records, index)
    assert (v["binary"]["tp"], v["binary"]["fn"]) == (1, 1)
    assert (v["open"]["tp"], v["open"]["fp"], v["open"]["fn"]) == (1, 1, 1)
    assert v["accuracy"] == 0.5
    assert v["_correct_ids"] == {"a", "c"}


def test_paper_table_4_pools_every_answer_of_an_image():
    from vindr_cxr_vqa.evaluate import PATHOLOGIES, eval_vqa_image
    index = {"i": {"boxes_raw": [{"class_name": "Cardiomegaly"},
                                 {"class_name": "Pleural effusion"}]}}
    # Yes/no wording is irrelevant: only which lesions the answers name.
    preds = {"i": ["Yes, there is cardiomegaly.",
                   "Cardiomegaly and atelectasis.",
                   "No pneumothorax is seen."]}        # negated: not claimed
    v = eval_vqa_image(preds, index)                  # every boxed lesion
    assert (v["tp"], v["fp"], v["fn"]) == (1, 1, 1)   # effusion never named
    assert v["tn"] == len(PATHOLOGIES) - 3
    assert v["n_images"] == 1 and v["f1"] == 0.5 and v["gt"] == "boxed"
    # Ground truth = what the questions asked about: effusion is not a miss.
    a = eval_vqa_image(preds, index, {"i": {"Cardiomegaly"}})
    assert (a["tp"], a["fp"], a["fn"]) == (1, 1, 0) and a["gt"] == "asked"


def test_hybrid_takes_precision_vs_boxed_and_recall_vs_asked():
    from vindr_cxr_vqa.results import render, vqa_hybrid
    # The fine-tuned val run: asked tp/fn, boxed tp/fp.
    vi = {"tp": 652, "fp": 1974, "fn": 7, "f1": 0.397, "n_images": 659,
          "boxed_gt": {"tp": 1189, "fp": 1437, "fn": 1102}}
    h = vqa_hybrid(vi)
    assert (h["precision"], h["recall"], h["f1"]) == (0.4528, 0.9894, 0.6213)
    assert vqa_hybrid({"tp": 1, "fp": 0, "fn": 0}) is None    # no boxed_gt
    # An eval JSON written before the hybrid existed still gets the row.
    out = render(None, {"vqa_image": vi}, "val")
    assert "reference only" in out and "0.621" in out


def test_combined_score_needs_the_answer_and_its_own_box():
    from vindr_cxr_vqa.evaluate import eval_grounding
    index = _one_image_index([(0, 0, 10, 10), (50, 50, 60, 60)])
    records = [_qa("a", "Where", "x"), _qa("b", "Where", "x"),
               _qa("c", "Where", "x")]
    preds = {"a": "<loc_0_0_10_10>",     # right box
             "b": "<loc_50_50_60_60>",   # a real lesion, but not this one
             "c": "<loc_0_0_10_10>"}     # right box, wrong answer
    g = eval_grounding(preds, records, index, 0.3, "pixel",
                       "bbox_fixed_orig", vqa_correct={"a", "b"})
    assert g["hit_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert g["grounded_accuracy"] == pytest.approx(1 / 3, abs=1e-4)


# --------------------------------------------------------------------------
# prediction-format diagnostics
# --------------------------------------------------------------------------
def test_diagnostics_spot_a_model_that_emits_no_boxes():
    from vindr_cxr_vqa.evaluate import diagnose_predictions
    d = diagnose_predictions({"a": ["The lungs are clear.", "Cardiomegaly."]})
    assert d["n_predictions"] == 2
    assert d["with_loc_span"] == 0 and d["with_loc_pct"] == 0.0
    assert d["sample"].startswith("The lungs")


def test_diagnostics_count_spans_not_boxes():
    from vindr_cxr_vqa.evaluate import diagnose_predictions
    d = diagnose_predictions({
        "a": ["Cardiomegaly <loc_001_002_003_004>.",
              "Two <loc_1_2_3_4> and <loc_5_6_7_8>.",
              "No span here."]})
    # Two of three predictions carry at least one span.
    assert d["with_loc_span"] == 2
    assert d["with_loc_pct"] == pytest.approx(66.7, abs=0.1)


def test_diagnostics_handle_no_predictions():
    from vindr_cxr_vqa.evaluate import diagnose_predictions
    d = diagnose_predictions({})
    assert d["n_predictions"] == 0 and d["with_loc_pct"] == 0.0


# --------------------------------------------------------------------------
# peft dispatcher shim
# --------------------------------------------------------------------------
def test_broken_peft_probe_is_disabled(monkeypatch):
    """A probe that raises is forced to False; a working one is untouched."""
    import sys
    import types

    import_utils = types.ModuleType("peft.import_utils")

    def raises():
        raise ImportError("Found an incompatible version of torchao")

    import_utils.is_torchao_available = raises
    import_utils.is_hqq_available = lambda: True

    dispatcher = types.ModuleType("peft.tuners.lora.torchao")
    dispatcher.is_torchao_available = raises

    peft = types.ModuleType("peft")
    peft.import_utils = import_utils
    for name, mod in (("peft", peft), ("peft.import_utils", import_utils),
                      ("peft.tuners.lora.torchao", dispatcher)):
        monkeypatch.setitem(sys.modules, name, mod)

    disabled = modeling.disable_broken_peft_dispatchers()
    assert disabled == ["is_torchao_available"]
    assert import_utils.is_torchao_available() is False
    # The dispatcher module bound the name itself, so it must be patched too.
    assert dispatcher.is_torchao_available() is False
    # A healthy probe keeps its real answer.
    assert import_utils.is_hqq_available() is True


def test_shim_is_a_no_op_without_peft(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "peft", None)
    assert modeling.disable_broken_peft_dispatchers() == []


def test_headline_table4_scores_p_and_r_against_the_same_boxed_lesions():
    from vindr_cxr_vqa.results import render, vqa_boxed
    vi = {"tp": 652, "fp": 1974, "fn": 7, "f1": 0.397, "n_images": 659,
          "boxed_gt": {"tp": 1189, "fp": 1437, "fn": 1102, "tn": 6000,
                       "precision": 0.4528, "recall": 0.5190, "f1": 0.4836,
                       "per_class": {}}}
    b = vqa_boxed(vi)
    # P and R are two views of ONE tp/fp/fn.
    assert b["precision"] == round(b["tp"] / (b["tp"] + b["fp"]), 4)
    assert b["recall"] == round(b["tp"] / (b["tp"] + b["fn"]), 4)
    assert b["gt"] == "boxed" and "per_class" not in b
    assert vqa_boxed({"tp": 1}) is None
    out = render(None, {"vqa_image": vi}, "val")
    assert "reference only" in out and "0.621" in out


def test_table4_per_question_counts_one_tp_fp_fn_against_the_asked_lesion():
    from vindr_cxr_vqa.evaluate import eval_vqa_lesion
    recs = [
        {"sample_id": "a", "image_id": "i", "type": "Where",
         "gt_finding": "Cardiomegaly"},
        {"sample_id": "b", "image_id": "i", "type": "What",
         "gt_finding": "Pleural effusion"},
        {"sample_id": "c", "image_id": "i", "type": "Which",
         "gt_finding": "Nodule/Mass"},
    ]
    preds = {
        # asked lesion named, nothing else: 1 TP
        "a": "Cardiomegaly is seen <loc_1_2_3_4>.",
        # asked lesion named plus another: 1 TP + 1 FP
        "b": "Pleural effusion and cardiomegaly <loc_1_2_3_4>.",
        # "c" never predicted: 1 FN
    }
    v = eval_vqa_lesion(preds, recs)
    assert (v["tp"], v["fp"], v["fn"]) == (2, 1, 1)
    # P and R are two views of the same counts.
    assert v["precision"] == round(2 / 3, 4) and v["recall"] == round(2 / 3, 4)
    assert v["n_questions"] == 3 and v["gt"] == "asked lesion"
    assert v["per_type"]["Which"]["fn"] == 1
