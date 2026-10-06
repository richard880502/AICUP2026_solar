"""Label-free threshold sweep for the thermal hotspot classifier on the test set.

For each threshold: how many IR hotspots / scenes are predicted and how often those scenes also contain an EO crack.
In the training GT, P(EO crack | IR hotspot scene) = 50% and the base rate of crack scenes is |crack scenes| / |scenes|, so
the observed overlap gives a rough precision estimate (assumes the test shares the train relationship; it is an
ESTIMATE, not a measurement). Estimated F1 uses the training hotspot rate as the expected number of GT hotspots.

    python scripts/hotspot_thr_sweep.py --src outputs/submissions/det_nms_c05.json
"""
import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np

from pvdefect.inference.hotspot_clf import load_gray01, thermal_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--model", default="outputs/checkpoints/hotspot_clf.joblib")
    ap.add_argument("--test-root", default="data/raw/9_30_test_set")
    ap.add_argument("--cap", type=int, default=2)
    ap.add_argument("--p-crack-given-hot", type=float, default=0.50, help="train GT: share of hotspot scenes that also have an EO crack")
    ap.add_argument("--gt-hot-per-scene", type=float, default=0.42, help="train GT: mean hotspots per IR image")
    ap.add_argument("--scores-out", default="data/cache/hotspot_test_scores.json")
    a = ap.parse_args()

    sub = json.loads(Path(a.src).read_text(encoding="utf-8")); clf = joblib.load(a.model)
    sid = lambda k: re.search(r"(test_\d+)", k).group(1)
    n_scenes = sum(1 for k in sub if "/IR/" in k)
    crack = {sid(k) for k, v in sub.items() if "/EO/" in k and any(o["label"] == "crack" for o in v)}
    base = len(crack) / n_scenes
    scores = {}
    for k, objs in sub.items():
        if "/IR/" in k and objs:
            scores[k] = clf.predict_proba(thermal_features(load_gray01(Path(a.test_root) / k), [np.array(o["points"], np.float32) for o in objs]))[:, 1].tolist()
    Path(a.scores_out).parent.mkdir(parents=True, exist_ok=True); Path(a.scores_out).write_text(json.dumps(scores))

    G = a.gt_hot_per_scene * n_scenes
    print(f"{len(scores)} IR images scored | EO-crack scenes {len(crack)} (base rate {base:.1%}) | assumed GT hotspots ~{G:.0f}")
    print(f"{'thr':>5s} {'hotspots':>8s} {'scenes':>6s} {'+crack':>6s} {'overlap':>7s} {'est.precision':>13s} {'est.TP':>6s} {'est.F1':>7s}")
    for thr in (0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
        n_h = 0; hs = set()
        for k, p in scores.items():
            top = [i for i in np.argsort(-np.asarray(p))[: a.cap] if p[i] >= thr]
            n_h += len(top)
            if top: hs.add(sid(k))
        if not hs:
            continue
        both = len(hs & crack); ov = both / len(hs)
        prec = float(np.clip((ov - base) / max(a.p_crack_given_hot - base, 1e-6), 0, 1))
        tp = prec * n_h
        print(f"{thr:5.2f} {n_h:8d} {len(hs):6d} {both:6d} {ov:7.0%} {prec:13.0%} {tp:6.0f} {2*tp/(n_h+G):7.3f}")


if __name__ == "__main__":
    main()
