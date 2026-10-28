"""Apply the panel-ROI hotspot classifier to the panels of an existing submission (e.g. #7) and emit hotspot = flagged panel polygon.

Classifier: logistic regression on frozen DINOv3-B features of rectified ROIs (clean + jittered train crops, all strict folds).
Threshold: best-F1 decision value of the strict 5-fold CV (jittered crops) unless --thr is given. Candidate polygons are ALL IR
polygons of --base (its panels and its own hotspots); everything not flagged is written as solar_panel.

    python scripts/pipeline/panel_roi_test.py --mode rel --base outputs/submissions/uploaded/final_official_IR_A_gray.json --out outputs/predictions/det_roi_rel.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import StandardScaler

from dino_seg import Dino
from panel_roi import embed, quad_of, rectify, to_channels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="rel", choices=["raw", "rel"])
    ap.add_argument("--base", required=True), ap.add_argument("--out", required=True)
    ap.add_argument("--test-root", default="data/processed/test_ir_gray")
    ap.add_argument("--thr", type=float, default=None)
    ap.add_argument("--cap", type=int, default=0, help="max hotspots per image (0 = no cap)")
    ap.add_argument("--summary", default=None)
    ap.add_argument("--device", default="0")
    a = ap.parse_args(); dev = f"cuda:{a.device}"
    d = dict(np.load(f"outputs/checkpoints/roi_feats_{a.mode}.npz", allow_pickle=True)); X = d["feats"].astype(np.float32); y, fold, jit = d["y"], d["fold"], d["jitter"]
    s = np.zeros(len(y))
    for k in np.unique(fold):
        tr, te = fold != k, fold == k; sc = StandardScaler().fit(X[tr])
        s[te] = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr]).decision_function(sc.transform(X[te]))
    p, r, t = precision_recall_curve(y[jit], s[jit]); f1 = 2 * p * r / np.maximum(p + r, 1e-9); i = int(np.argmax(f1[:-1])); thr_cv = float(t[i])
    thr = a.thr if a.thr is not None else thr_cv; print(f"CV best F1 {f1[i]:.3f} (P {p[i]:.3f} R {r[i]:.3f}) at decision {thr_cv:.2f}; using {thr:.2f}", flush=True)
    sc = StandardScaler().fit(X); clf = LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit(sc.transform(X), y)
    enc = Dino("/tmp2/richard/models/dinov3/dinov3-vitb16-pretrain-lvd1689m", dev); sub = json.loads(Path(a.base).read_text(encoding="utf-8"))
    reason = next(o["reason"] for k, v in sub.items() if "/IR/" in k for o in v if o["label"] == "hotspot"); allsc, nh = [], 0
    for k, objs in sub.items():
        if "/IR/" not in k or not objs: continue
        gray = cv2.imread(str(Path(a.test_root) / k), 0).astype(np.float32) / 255; ch = []
        for o in objs:
            crop, valid = rectify(gray, quad_of(o["points"])); ch.append(to_channels(crop, valid, a.mode))
        sco = clf.decision_function(sc.transform(np.concatenate([embed(enc, ch[b:b + 128], dev) for b in range(0, len(ch), 128)]).astype(np.float32))); allsc += sco.tolist()
        order = [i for i in np.argsort(-sco) if sco[i] >= thr]; pick = set(order[: a.cap] if a.cap else order)
        for i, o in enumerate(objs):
            if i in pick: o["label"] = "hotspot"; o["reason"] = reason; nh += 1
            else: o["label"] = "solar_panel"; o.pop("reason", None)
    Path(a.out).write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")
    allsc = np.array(allsc); info = {"mode": a.mode, "threshold": thr, "cv_threshold": thr_cv, "polygons": int(len(allsc)), "hotspots": nh, "share_flagged": float((allsc >= thr).mean()), "train_hotspot_rate": float(y[~jit].mean())}
    print(json.dumps(info, indent=1)); 
    if a.summary: Path(a.summary).write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
