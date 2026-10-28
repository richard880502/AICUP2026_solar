"""Panel-level DINOv3 hotspot classifier -> test candidate (IR hotspot = the panel polygons the classifier flags).

Train: logistic regression on frozen DINOv3 mean-pooled panel features (raw + relative-to-image-mean) saved by dino_panel_probe.py
(full size and x0.5 images together, all strict folds). The decision threshold is the best-F1 threshold of the strict grouped CV at x0.5.
Test: candidate polygons are all IR polygons of an existing submission (YOLO panels + its own hotspots); each is scored and the top ones
above the threshold (cap per image) become `hotspot`, the rest `solar_panel`. Writes a source JSON for finalize_submission.py and a
score summary (label-free: how many test panels are flagged vs the training rate is a domain-shift check, not an accuracy).

    python scripts/pipeline/dino_panel_test.py --base outputs/submissions/candidates/final_official_IR_A.json --out outputs/predictions/det_dino_panel.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import StandardScaler

from dino_seg import Dino, to_input


def rel(X, img):
    out = np.empty_like(X)
    for i in np.unique(img):
        m = img == i; out[m] = X[m] - X[m].mean(0)
    return np.hstack([X, out])


def fit(models_feats, C=0.01):
    X = np.concatenate([rel(f["raw"], f["img"]) for f in models_feats]); y = np.concatenate([f["y"] for f in models_feats])
    sc = StandardScaler().fit(X)
    return sc, LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(X), y)


def cv_threshold(f, C=0.01):
    X = rel(f["raw"], f["img"]); y, F = f["y"], f["fold"]; s = np.zeros(len(y))
    for k in np.unique(F):
        tr = F != k; sc = StandardScaler().fit(X[tr]); clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
        s[F == k] = clf.decision_function(sc.transform(X[F == k]))
    p, r, t = precision_recall_curve(y, s); f1 = 2 * p * r / np.maximum(p + r, 1e-9)
    return float(t[int(np.argmax(f1[:-1]))]), float(f1.max()), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="official-format submission whose IR polygons are scored")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", default="outputs/experiments/dino_panel_test_summary.json")
    ap.add_argument("--feats", nargs="+", default=["outputs/checkpoints/panel_probe_feats_x1.0.npz", "outputs/checkpoints/panel_probe_feats_x0.5.npz"])
    ap.add_argument("--test-root", default="data/raw/9_30_test_set")
    ap.add_argument("--model", default="dinov3-vitb16-pretrain-lvd1689m")
    ap.add_argument("--models-dir", default="/tmp2/richard/models/dinov3")
    ap.add_argument("--up", type=float, default=2.0)
    ap.add_argument("--cap", type=int, default=2)
    ap.add_argument("--thr", type=float, default=None, help="decision threshold (default: best-F1 of the strict CV at x0.5)")
    ap.add_argument("--keep-yolo-hotspots", action="store_true", help="union: also keep the base submission's own hotspots")
    ap.add_argument("--device", default="0")
    a = ap.parse_args(); dev = f"cuda:{a.device}"
    feats = [dict(np.load(p, allow_pickle=True)) for p in a.feats]
    thr_cv, f1_cv, _ = cv_threshold(feats[-1]); thr = a.thr if a.thr is not None else thr_cv
    sc, clf = fit(feats); print(f"strict-CV best-F1 {f1_cv:.3f} at decision threshold {thr_cv:.2f}; using {thr:.2f}", flush=True)
    enc = Dino(f"{a.models_dir}/{a.model}", dev); sub = json.loads(Path(a.base).read_text(encoding="utf-8"))
    reason = next(o["reason"] for k, v in sub.items() if "/IR/" in k for o in v if o["label"] == "hotspot")
    all_scores, n_hot, n_poly, n_img_hot = [], 0, 0, 0
    for k, objs in sub.items():
        if "/IR/" not in k or not objs: continue
        im = cv2.cvtColor(cv2.imread(str(Path(a.test_root) / k)), cv2.COLOR_BGR2RGB); H, W = im.shape[:2]
        with torch.no_grad(): f = enc(to_input([im], a.up, dev))[0].cpu().numpy()
        C, h, w = f.shape; X = []
        for o in objs:
            m = np.zeros((h, w), np.uint8); cv2.fillPoly(m, [np.round(np.array(o["points"]) * [w / W, h / H]).astype(np.int32)], 1)
            if m.sum() == 0:
                cx, cy = np.mean(o["points"], 0); m[min(int(cy * h / H), h - 1), min(int(cx * w / W), w - 1)] = 1
            X.append(f[:, m.astype(bool)].mean(1))
        X = np.array(X); s = clf.decision_function(sc.transform(np.hstack([X, X - X.mean(0)]))); all_scores += s.tolist()
        pick = [i for i in np.argsort(-s)[: a.cap] if s[i] >= thr]
        for i, o in enumerate(objs):
            was = o["label"] == "hotspot"
            if i in pick: o["label"] = "hotspot"; o["reason"] = reason
            elif was and a.keep_yolo_hotspots: pass
            else: o["label"] = "solar_panel"; o.pop("reason", None)
        n_poly += len(objs); n_hot += sum(o["label"] == "hotspot" for o in objs); n_img_hot += any(o["label"] == "hotspot" for o in objs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")
    sc_arr = np.array(all_scores); tr_rate = float(feats[-1]["y"].mean())
    out = {"threshold": thr, "cv_best_f1_x0.5": f1_cv, "test_polygons": n_poly, "hotspots_emitted": int(n_hot), "images_with_hotspot": int(n_img_hot),
           "train_hotspot_rate_per_polygon": tr_rate, "test_share_above_threshold": float((sc_arr >= thr).mean()),
           "test_score_percentiles": {str(q): float(np.percentile(sc_arr, q)) for q in (10, 50, 90, 99)}}
    print(json.dumps(out, indent=1)); Path(a.summary).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
