"""Train the relative-thermal hotspot classifier on IR train GT, pick its threshold out-of-fold, apply it to the test IR
candidates of a detection submission, and report a label-free sanity check (agreement with EO crack on the same scene id).

    python scripts/hotspot_clf_apply.py --src outputs/submissions/det_nms_c05.json --out outputs/submissions/det_nms_c05_hsclf.json
Only the IR panel/hotspot objects are re-labelled; EO objects are copied unchanged.
"""
import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

from pvdefect.datasets.labelme import load_train
from pvdefect.datasets.near_dup import thumbnail_vec
from pvdefect.inference.hotspot_clf import load_gray01, thermal_features


def make_clf():
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--test-root", default="data/raw/9_30_test_set")
    ap.add_argument("--group-thr", type=float, default=0.85, help="scene-grouping strictness for the out-of-fold threshold choice")
    ap.add_argument("--max-per-image", type=int, default=2, help="GT has at most 2 hotspots per image")
    ap.add_argument("--model-out", default="outputs/checkpoints/hotspot_clf.joblib")
    ap.add_argument("--thr", type=float, default=None, help="override the out-of-fold F1-optimal threshold")
    a = ap.parse_args()

    samples = load_train(a.train_root, "IR")
    V = np.stack([thumbnail_vec(s.image_path) for s in samples])
    groups_img = connected_components(csr_matrix((V @ V.T) >= a.group_thr), directed=False)[1]
    X, Y, G = [], [], []
    for si, s in enumerate(samples):
        polys = [sh.points for sh in s.shapes]; F = thermal_features(load_gray01(s.image_path), polys)
        med = np.median([Polygon(p).area for p in polys])
        for sh, f, p in zip(s.shapes, F, polys):
            if sh.label == "hotspot" and Polygon(p).area < 0.5 * med:
                continue  # small local hotspot: a different object, not a panel-level label
            X.append(f); Y.append(int(sh.label == "hotspot")); G.append(groups_img[si])
    X, Y, G = np.array(X), np.array(Y), np.array(G)
    print(f"train rows {len(Y)} | hotspot {Y.sum()} ({Y.mean():.2%}) | scene groups@{a.group_thr}: {G.max()+1}", flush=True)

    if a.thr is None:
        oof = np.zeros(len(Y))
        for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, Y, G):
            oof[va] = make_clf().fit(X[tr], Y[tr]).predict_proba(X[va])[:, 1]
        best = max(((2 * ((oof >= t) & (Y == 1)).sum() / max((oof >= t).sum() + Y.sum(), 1)), t) for t in np.linspace(0.05, 0.95, 37))
        thr = best[1]
        tp = ((oof >= thr) & (Y == 1)).sum(); pred = (oof >= thr).sum()
        print(f"out-of-fold: threshold {thr:.3f} -> precision {tp/max(pred,1):.3f} recall {tp/Y.sum():.3f} F1 {2*tp/(pred+Y.sum()):.3f}", flush=True)
    else:
        thr = a.thr
        print(f"using given threshold {thr:.3f} (out-of-fold step skipped)", flush=True)
    clf = make_clf().fit(X, Y); Path(a.model_out).parent.mkdir(parents=True, exist_ok=True); joblib.dump(clf, a.model_out)

    sub = json.loads(Path(a.src).read_text(encoding="utf-8"))
    reason = next(o["reason"] for v in sub.values() for o in v if o["label"] == "hotspot")  # fixed hotspot sentence of the source
    n_before = n_after = 0; imgs = 0; hs_ids = set()
    for k, objs in sub.items():
        if "/IR/" not in k or not objs:
            continue
        n_before += sum(o["label"] == "hotspot" for o in objs)
        polys = [np.array(o["points"], np.float32) for o in objs]
        p = clf.predict_proba(thermal_features(load_gray01(Path(a.test_root) / k), polys))[:, 1]
        top = [i for i in np.argsort(-p)[: a.max_per_image] if p[i] >= thr]
        for i, o in enumerate(objs):
            if i in top:
                o["label"] = "hotspot"; o["reason"] = o.get("reason") or reason
            else:
                o["label"] = "solar_panel"; o.pop("reason", None)
        n_after += len(top); imgs += bool(top)
        if top: hs_ids.add(re.search(r"(test_\d+)", k).group(1))
    Path(a.out).write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")
    n_ir = sum(1 for k, v in sub.items() if "/IR/" in k and v)
    print(f"\nTEST IR: YOLO hotspots {n_before} -> classifier hotspots {n_after} in {imgs}/{n_ir} images ({imgs/n_ir:.1%}; train GT 40.9%)")

    crack_ids = {re.search(r"(test_\d+)", k).group(1) for k, v in sub.items() if "/EO/" in k and any(o["label"] == "crack" for o in v)}
    n = n_ir; both = len(crack_ids & hs_ids)
    chance = len(crack_ids) * len(hs_ids) / n
    print(f"label-free check on test (same scene id): EO-crack scenes {len(crack_ids)}, IR-hotspot scenes {len(hs_ids)}, both {both}  | expected by chance {chance:.1f}"
          f"  | P(IR hotspot | EO crack) = {both/max(len(crack_ids),1):.0%}  (train GT: 83%; old YOLO hotspots: ~2%)")


if __name__ == "__main__":
    main()
