# Demo UI for the committee: design (short)

**Intent.** The inference UI (`ui/`, served by `vindr_cxr_vqa/serve.py`) will
be shown live to the thesis advisor and committee. They should understand at a
glance what the model was asked, what it answered, and whether its box landed,
without reading technical output.

**Approaches considered.**
- A: replay precomputed predictions (`preds_val_*.jsonl`), with live
  inference as a fallback. Instant answers, base vs fine-tuned side by side.
- **B (picked): keep live inference and polish the UI.** The user wants a real
  inference demo.
- C: run on a Kaggle GPU behind ngrok. Fast, but fragile during a live
  session.

**Decided with the user.**
1. Show only the ground-truth box of the lesion the question asks about: the
   one box the dataset ties to that question (`bbox_fixed_orig`, the same box
   the grounding score uses). Do not show every radiologist box on the image.
   IoU and hit/miss are judged against that box.
2. Make the UI prettier and clearer for a non-technical audience.

**My calls (each can be corrected).**
- `serve.py` returns `target_box` (pixel + rel + class) alongside the existing
  `gt_boxes`, and adds `target_iou` and `target_hit`. The UI draws only
  `target_box`. If the question was edited away from the dataset question, or
  the image was uploaded, there is no target and the UI says so.
- Verdict card at the top of the result column: whether the asked finding was
  named, and whether the box hit (IoU ≥ 0.3), each with a colour.
- Vietnamese finding names with the English name, and Vietnamese question-type
  labels.
- Waiting state: a progress bar with elapsed time against an estimate taken
  from the previous answer's latency (default 80 s on CPU).
- The backend URL moves behind a ⚙ settings toggle. Raw `<loc>`, the pixel
  table, the raw string and the dataset answer go into a closed
  "Chi tiết kỹ thuật" section.
- Larger image, legend on the image. Keep the dark theme.

**Non-goals.** No precomputed-replay mode, no base-vs-fine-tuned comparison, no
change to how the model is prompted or to evaluation.
