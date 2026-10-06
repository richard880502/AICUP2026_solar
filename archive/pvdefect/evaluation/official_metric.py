"""Official evaluator reproduction (plan §28, Phase 0).

NOT IMPLEMENTED ON PURPOSE. Everything downstream (polygon epsilon, thresholds, model
selection) is supposed to be tuned against this, so a guessed metric is worse than none.

Needed from the competition page / baseline code before this can be written:
  * submission file format (JSON? COCO-style? polygon coordinate convention, per-image keys)
  * how polygons are matched to GT (IoU threshold(s), class-aware or not, one-to-one matching)
  * how the segmentation score and the root-cause text score are combined
  * the text metric (BLEU / ROUGE / BERTScore / LLM judge ...) - only matters from Phase 8
  * whether the leaderboard supplies a reference scorer; if so, vendor it verbatim and test
    ours against it on a few hand-made submissions.

Target API (so callers can be written now):

    score(pred: list[dict], gt: list[dict]) -> dict   # {"total": float, ...components}
"""
from __future__ import annotations


def score(pred: list[dict], gt: list[dict]) -> dict:
    raise NotImplementedError("Official metric not reproduced yet - see module docstring.")
