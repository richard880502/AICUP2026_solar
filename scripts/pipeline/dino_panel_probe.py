"""Panel-level probe: do frozen DINOv3 features, pooled inside each IR panel polygon, tell hotspot panels from normal ones?

Training hotspots are panel-sized polygons that REPLACE the panel polygon, so "is this panel a hotspot" is the real question
(DINOv3 pixel segmentation drew small blobs on test, see dino_test_compare.py). Per polygon: mean patch token inside it
(raw) and the same minus the mean over all polygons of the image (relative: same-scene panels are the reference, which is
what a human does). Logistic regression, grouped CV on the STRICT scene groups (splits_strict.json, K=60), evaluated on images at
full size and shrunk x0.5 onto a black canvas (test-like panel size). Reports AUC and best-F1 per feature set.

    python scripts/pipeline/dino_panel_probe.py --model dinov3-vitb16-pretrain-lvd1689m --device 0 --out-json outputs/experiments/scaled/dino_panel_probe_vitb.json
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score
from sklearn.preprocessing import StandardScaler

from dino_seg import Dino, render, to_input
from pvdefect.datasets.labelme import load_train


def feats(enc, sample, scale, up, dev, rng):
    im, _, gt = render(sample, scale, rng)
    with torch.no_grad():
        f = enc(to_input([im], up, dev))[0].cpu().numpy()  # (C, h, w)
    C, h, w = f.shape; H, W = im.shape[:2]; X, y, A = [], [], []
    for g in gt:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.round(np.array(g["points"]) * [w / W, h / H]).astype(np.int32)], 1)
        if m.sum() == 0:  # polygon smaller than a token: take the token under its centre
            cx, cy = np.mean(g["points"], 0); m[min(int(cy * h / H), h - 1), min(int(cx * w / W), w - 1)] = 1
        X.append(f[:, m.astype(bool)].mean(1)); y.append(int(g["label"] == "hotspot")); A.append(cv2.contourArea(np.array(g["points"], np.float32)))
    return np.array(X), np.array(y), np.array(A)


def best_f1(y, s):
    p, r, _ = precision_recall_curve(y, s); f = 2 * p * r / np.maximum(p + r, 1e-9)
    return float(f.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dinov3-vitb16-pretrain-lvd1689m")
    ap.add_argument("--models-dir", default="/tmp2/richard/models/dinov3")
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--splits", default="data/processed/splits_strict.json")
    ap.add_argument("--up", type=float, default=2.0)
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.5])
    ap.add_argument("--device", default="0")
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args(); dev = f"cuda:{a.device}"
    enc = Dino(f"{a.models_dir}/{a.model}", dev); sp = json.loads(Path(a.splits).read_text()); fold_of = dict(zip(sp["ids"], sp["fold"]))
    items = load_train(a.train_root, "IR"); out = {}
    for scale in a.scales:
        rng = np.random.default_rng(0); X, y, F, G, AR, IMG = [], [], [], [], [], []
        for s in items:
            x, lab, ar = feats(enc, s, scale, a.up, dev, rng)
            if len(x) == 0: continue
            X.append(x); y.append(lab); AR.append(ar); F += [fold_of[s.sample_id]] * len(x); G += [s.sample_id] * len(x)
        raw = np.concatenate(X); rel = np.concatenate([x - x.mean(0) for x in X]); y = np.concatenate(y); F = np.array(F)
        AR = np.concatenate(AR); la = np.log(np.sqrt(AR) + 1)[:, None]; G = np.array(G)
        np.savez_compressed(f"outputs/checkpoints/panel_probe_feats_x{scale}.npz", raw=raw, y=y, fold=F, area=AR, img=G)
        n_img = [len(x) for x in X]; print(f"scale {scale}: {len(y)} polygons, {y.sum()} hotspot, {len(X)} images", flush=True)
        bins = np.quantile(la[:, 0], np.linspace(0, 1, 6)); b = np.clip(np.digitize(la[:, 0], bins[1:-1]), 0, 4)
        for name, M in (("size_only", np.hstack([la, la ** 2])), ("raw", raw), ("relative", rel), ("raw+relative", np.hstack([raw, rel]))):
            s_all = np.zeros(len(y))
            for k in sorted(set(F)):
                tr, te = F != k, F == k
                sc = StandardScaler().fit(M[tr]); clf = LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced").fit(sc.transform(M[tr]), y[tr])
                s_all[te] = clf.decision_function(sc.transform(M[te]))
            auc = roc_auc_score(y, s_all); f1 = best_f1(y, s_all); per = [roc_auc_score(y[F == k], s_all[F == k]) for k in sorted(set(F)) if y[F == k].sum() > 0]
            # AUC inside each size quintile (size no longer separates the classes there)
            sz = [roc_auc_score(y[b == q], s_all[b == q]) if 0 < y[b == q].sum() < (b == q).sum() else float("nan") for q in range(5)]
            out[f"{scale}/{name}"] = {"auc": auc, "best_f1": f1, "auc_per_fold": per, "auc_per_size_quintile": sz}
            print(f"  {name:13s} AUC {auc:.3f} (folds {np.round(per, 2).tolist()}) best-F1 {f1:.3f} | within-size-quintile AUC {np.round(sz, 2).tolist()}", flush=True)
    if a.out_json:
        Path(a.out_json).parent.mkdir(parents=True, exist_ok=True); Path(a.out_json).write_text(json.dumps({"model": a.model, "up": a.up, "results": out}, indent=1))


if __name__ == "__main__":
    main()
