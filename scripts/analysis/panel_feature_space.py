"""Panel-level feature space: where do test IR panels differ from train panels?

Every panel (train: labelled polygons; test: the polygons of the #25 submission) is warped to a canonical 64x96 grey crop.  Two feature sets:
  dino  DINOv3 ViT-B/16 CLS + mean patch token of the crop (frozen, ImageNet normalisation)
  hand  log area, aspect, median grey, shift vs the image's other panels, peak above own median, inner std, image median, image dynamic range
Outputs (local only, contain competition images) in outputs/experiments/panel_space/:
  umap_<feat>.png        UMAP coloured by domain / train label / test prediction
  thumbmap_dino.jpg      UMAP plane binned into a grid, one representative crop per cell, border = majority domain
  ood_test_panels.jpg    test panels farthest from every train panel (DINO cosine), with their nearest train panel
  report.txt             domain separability (5-fold AUC) and per-feature shift (KS)

    python scripts/analysis/panel_feature_space.py --device 1
"""
import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, ".")
from panel_roi import quad_of  # noqa: E402
from pvdefect.datasets.labelme import load_train  # noqa: E402
from make_transplant import hotspot_type  # noqa: E402

OUT = Path("outputs/experiments/panel_space"); W, H = 64, 96
SUB = "outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json"
DINO = "/tmp2/richard/models/dinov3/dinov3-vitb16-pretrain-lvd1689m"
DOMAINS = ("train", "test grey", "test false-colour"); DCOL = {"train": (0.2, 0.4, 0.9), "test grey": (0.1, 0.7, 0.2), "test false-colour": (0.9, 0.3, 0.1)}


def canon(g, q):
    M = cv2.getPerspectiveTransform(q.astype(np.float32), np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32))
    return cv2.warpPerspective(g, M, (W, H), flags=cv2.INTER_LINEAR)


def pmed(g, q):
    m = np.zeros(g.shape, np.uint8); cv2.fillConvexPoly(m, np.round(q).astype(np.int32), 1); v = g[m.astype(bool)]; return float(np.median(v)) if v.size else 0.0


def hand(g, q, meds, i, crop):
    inner = crop[8:-8, 8:-8].astype(np.float32); med = float(np.median(inner)); nz = g[g > 5]; others = np.delete(meds, i)
    return [np.log(max(cv2.contourArea(q), 1)), (np.linalg.norm(q[1] - q[0]) / max(np.linalg.norm(q[3] - q[0]), 1)), med, meds[i] - (np.median(others) if len(others) else meds[i]),
            float(np.percentile(inner, 99.5) - med), float(inner.std()), float(np.median(nz)) if nz.size else 0, float(np.percentile(nz, 95) - np.percentile(nz, 5)) if nz.size else 0]


HAND = ["log_area", "aspect", "median", "shift_vs_others", "peak", "inner_std", "image_median", "image_range"]


def collect(cap, seed):
    rng = random.Random(seed); rows = []; crops = []; feats = []
    for s in load_train("data/raw/9_16_train_set/train", "IR"):
        g = cv2.imread(str(s.image_path), 0); P = [x for x in s.shapes if x.label in ("solar_panel", "hotspot") and cv2.contourArea(np.asarray(x.points, np.float32)) >= 150]
        if not P: continue
        Q = [quad_of(x.points) for x in P]; meds = np.array([pmed(g, q) for q in Q]); idx = [i for i, x in enumerate(P) if x.label == "hotspot"]; nor = [i for i, x in enumerate(P) if x.label != "hotspot"]; rng.shuffle(nor)
        for i in idx + nor[:cap]:
            c = canon(g, Q[i]); crops.append(c); feats.append(hand(g, Q[i], meds, i, c))
            rows.append({"domain": "train", "img": s.sample_id, "label": hotspot_type(g, P, P[i]) if P[i].label == "hotspot" else "normal"})
    sub = json.load(open(SUB)); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
    for k in sorted(x for x in sub if "/IR/" in x):
        g = cv2.imread(f"data/processed/test_ir_gray/{k}", 0); P = [o for o in sub[k] if len(o["points"]) >= 3 and cv2.contourArea(np.asarray(o["points"], np.float32)) >= 150]
        if not P: continue
        Q = [quad_of(o["points"]) for o in P]; meds = np.array([pmed(g, q) for q in Q]); idx = [i for i, o in enumerate(P) if o["label"] == "hotspot"]; nor = [i for i, o in enumerate(P) if o["label"] != "hotspot"]; rng.shuffle(nor)
        for i in idx + nor[:cap]:
            c = canon(g, Q[i]); crops.append(c); feats.append(hand(g, Q[i], meds, i, c))
            rows.append({"domain": "test false-colour" if k in cols else "test grey", "img": Path(k).stem, "label": "pred hot" if P[i]["label"] == "hotspot" else "normal"})
    return rows, np.stack(crops), np.array(feats, np.float32)


@torch.no_grad()
def dino_embed(crops, device):
    from transformers import AutoModel
    m = AutoModel.from_pretrained(DINO, dtype=torch.float16).to(device).eval(); nx = 1 + getattr(m.config, "num_register_tokens", 0); out = []
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    for b in range(0, len(crops), 256):
        x = torch.from_numpy(crops[b:b + 256]).to(device).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
        x = torch.nn.functional.interpolate(x, size=(192, 128), mode="bilinear", align_corners=False); x = ((x - mean) / std).half()
        h = m(pixel_values=x).last_hidden_state; out.append(torch.cat([h[:, 0], h[:, nx:].mean(1)], 1).float().cpu().numpy())
    e = np.concatenate(out); return e / np.linalg.norm(e, axis=1, keepdims=True)


def plot_umap(Z, rows, name):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    dom = np.array([r["domain"] for r in rows]); lab = np.array([r["label"] for r in rows]); fig, ax = plt.subplots(1, 3, figsize=(21, 7))
    for d in DOMAINS:
        s = dom == d; ax[0].scatter(Z[s, 0], Z[s, 1], s=2, alpha=0.35, color=DCOL[d], label=f"{d} ({s.sum()})")
    ax[0].legend(markerscale=6); ax[0].set_title(f"{name}: domain")
    ax[1].scatter(Z[:, 0], Z[:, 1], s=1, color="0.85")
    for l, c in (("normal", "0.55"), ("point", "red"), ("spread", "orange"), ("area", "purple")):
        s = (dom == "train") & (lab == l); ax[1].scatter(Z[s, 0], Z[s, 1], s=2 if l == "normal" else 9, color=c, label=f"train {l} ({s.sum()})")
    ax[1].legend(markerscale=3); ax[1].set_title(f"{name}: train labels")
    ax[2].scatter(Z[:, 0], Z[:, 1], s=1, color="0.85"); s = dom == "train"; ax[2].scatter(Z[s, 0], Z[s, 1], s=1, color=(0.6, 0.7, 0.95))
    for d, c in (("test grey", "green"), ("test false-colour", "red")):
        s = (dom == d) & (lab == "pred hot"); ax[2].scatter(Z[s, 0], Z[s, 1], s=6, color=c, label=f"{d} predicted hot (#25) ({s.sum()})")
    ax[2].legend(markerscale=3); ax[2].set_title(f"{name}: #25 predicted hotspots (light blue = train)")
    for a in ax: a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(OUT / f"umap_{name}.png", dpi=110); plt.close(fig)


def thumbmap(Z, rows, crops, n=14, size=(48, 72)):
    dom = np.array([r["domain"] for r in rows]); lo, hi = Z.min(0), Z.max(0); cell = np.floor((Z - lo) / (hi - lo + 1e-9) * n).astype(int).clip(0, n - 1)
    canvas = np.full((n * (size[1] + 6), n * (size[0] + 6), 3), 255, np.uint8); col = {"train": (230, 100, 50), "test grey": (50, 180, 50), "test false-colour": (40, 60, 230)}
    for cx in range(n):
        for cy in range(n):
            ii = np.where((cell[:, 0] == cx) & (cell[:, 1] == cy))[0]
            if not len(ii): continue
            maj = max(DOMAINS, key=lambda d: (dom[ii] == d).sum()); share = (dom[ii] == maj).mean(); j = ii[np.argmin(np.linalg.norm(Z[ii] - Z[ii].mean(0), axis=1))]
            t = cv2.cvtColor(cv2.resize(crops[j], size), cv2.COLOR_GRAY2BGR); t = cv2.copyMakeBorder(t, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=col[maj] if share > 0.6 else (160, 160, 160))
            y = (n - 1 - cy) * (size[1] + 6); x = cx * (size[0] + 6); canvas[y:y + t.shape[0], x:x + t.shape[1]] = t
    cv2.imwrite(str(OUT / "thumbmap_dino.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="1"); ap.add_argument("--cap", type=int, default=20); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True); dev = f"cuda:{a.device}"
    rows, crops, hf = collect(a.cap, a.seed); E = dino_embed(crops, dev); np.savez_compressed(OUT / "cache.npz", crops=crops, hand=hf, dino=E, rows=json.dumps(rows))
    import umap
    from scipy.stats import ks_2samp
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    dom = np.array([r["domain"] for r in rows]); img = np.array([r["img"] for r in rows]); Hs = StandardScaler().fit_transform(hf); rep = [f"panels: " + ", ".join(f"{d} {(dom == d).sum()}" for d in DOMAINS)]
    for name, X in (("dino", E), ("hand", Hs)):
        Z = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0, metric="cosine" if name == "dino" else "euclidean").fit_transform(X); plot_umap(Z, rows, name)
        if name == "dino": thumbmap(Z, rows, crops); Zd = Z
        for d in ("test grey", "test false-colour"):
            s = (dom == "train") | (dom == d); y = (dom[s] == d).astype(int)
            p = cross_val_predict(LogisticRegression(max_iter=2000, C=0.5), X[s], y, cv=GroupKFold(5), groups=img[s], method="predict_proba")[:, 1]
            rep.append(f"{name}: train vs {d}: 5-fold (grouped by image) domain AUC = {roc_auc_score(y, p):.3f}   (0.5 = indistinguishable)")
    rep.append("\nper-feature shift (KS statistic, median train -> median test):")
    for j, f in enumerate(HAND):
        t = hf[dom == "train", j]
        rep.append(f"  {f:16s} " + " | ".join(f"{d}: KS {ks_2samp(t, hf[dom == d, j]).statistic:.2f} ({np.median(t):.2f} -> {np.median(hf[dom == d, j]):.2f})" for d in ("test grey", "test false-colour")))
    tr = np.where(dom == "train")[0]; te = np.where(dom != "train")[0]; nn = NearestNeighbors(n_neighbors=1, metric="cosine").fit(E[tr]); dte, jte = nn.kneighbors(E[te])
    nn2 = NearestNeighbors(n_neighbors=40, metric="cosine").fit(E[tr]); dtr, jtr = nn2.kneighbors(E[tr]); self_d = np.array([next((dd for dd, jj in zip(dtr[i], jtr[i]) if img[tr[jj]] != img[tr[i]]), dtr[i, -1]) for i in range(len(tr))])
    thr = np.percentile(self_d, 95); rep.append(f"\nnearest-train-panel cosine distance (other image): train p50 {np.median(self_d):.3f} p95 {thr:.3f}")
    for d in ("test grey", "test false-colour"):
        s = dom[te] == d; rep.append(f"  {d}: p50 {np.median(dte[s, 0]):.3f}; share beyond the train p95 = {(dte[s, 0] > thr).mean():.0%}")
    lab = np.array([r["label"] for r in rows])
    for d in ("test grey", "test false-colour"):
        for l in ("pred hot", "normal"):
            s = (dom[te] == d) & (lab[te] == l)
            if s.any(): rep.append(f"  {d} {l}: share beyond train p95 = {(dte[s, 0] > thr).mean():.0%} (n={s.sum()})")
    order = np.argsort(-dte[:, 0])[:24]; tiles = []
    for o in order:
        a_ = cv2.cvtColor(cv2.resize(crops[te[o]], (64, 96)), cv2.COLOR_GRAY2BGR); b_ = cv2.cvtColor(cv2.resize(crops[tr[jte[o, 0]]], (64, 96)), cv2.COLOR_GRAY2BGR)
        t = np.hstack([a_, np.full((96, 3, 3), 255, np.uint8), b_]); t = cv2.copyMakeBorder(t, 14, 4, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)); cv2.putText(t, f"{rows[te[o]]['img']} {dte[o, 0]:.2f}", (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 1); tiles.append(t)
    cv2.imwrite(str(OUT / "ood_test_panels.jpg"), np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, 24, 6)]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    (OUT / "report.txt").write_text("\n".join(rep) + "\n"); print("\n".join(rep))


if __name__ == "__main__":
    main()
