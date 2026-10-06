"""CNN panel classifier for hotspot (GPU), compared with the gradient-boosting baseline on the SAME grouped folds.

Each polygon (solar_panel, or panel-sized hotspot) is cropped from the IR image (bbox + margin, resized to --size) into 3 channels:
  0 gray crop, 1 crop relative to the image's other panels (gray - median panel mean + 0.5), 2 polygon mask.
Position is never given. ImageNet-pretrained ResNet18, trained on all positives + subsampled negatives per fold.
Folds: StratifiedGroupKFold(5, seed 0) over scene groups (near-duplicate clusters at --group-thr), identical to hotspot_clf_apply.

    OMP_NUM_THREADS=3 python scripts/hotspot_cnn.py --device cuda:0
"""
import argparse
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import Polygon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from pvdefect.datasets.labelme import load_train
from pvdefect.datasets.near_dup import thumbnail_vec
from pvdefect.inference.hotspot_clf import load_gray01, thermal_features


def crops_for(gray, polys, size, margin=0.15):
    """(n, 3, size, size) uint8 crops for all polygons of one image."""
    means = []
    masks = []
    for p in polys:
        m = np.zeros(gray.shape, np.uint8); cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1); masks.append(m.astype(bool))
        means.append(gray[masks[-1]].mean() if masks[-1].any() else 0.0)
    med = float(np.median(means)); H, W = gray.shape; out = []
    for p, m in zip(polys, masks):
        x0, y0 = p.min(0); x1, y1 = p.max(0); mx, my = max((x1 - x0) * margin, 2), max((y1 - y0) * margin, 2)
        a, b, c, d = int(max(0, x0 - mx)), int(max(0, y0 - my)), int(min(W, x1 + mx)) + 1, int(min(H, y1 + my)) + 1
        g = gray[b:d, a:c]; chans = [g, np.clip(g - med + 0.5, 0, 1), m[b:d, a:c].astype(np.float32)]
        out.append(np.stack([cv2.resize(ch, (size, size), interpolation=cv2.INTER_AREA) for ch in chans]))
    return (np.stack(out) * 255).astype(np.uint8)


def metrics(y, p):
    best = max(2 * ((p >= t) & (y == 1)).sum() / max((p >= t).sum() + y.sum(), 1) for t in np.linspace(0.02, 0.98, 49))
    return roc_auc_score(y, p), average_precision_score(y, p), best


def make_net(pretrained=True):
    import torchvision
    try:
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None)
    except Exception as e:  # offline: fall back to random init, say so
        print("  (ImageNet weights unavailable, random init):", type(e).__name__); net = torchvision.models.resnet18(weights=None)
    net.fc = nn.Linear(512, 1)
    return net


def train_predict(Xtr, ytr, Xte, dev, epochs, seed, neg_ratio=6, bs=128):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = make_net().to(dev); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
    pos, neg = np.nonzero(ytr == 1)[0], np.nonzero(ytr == 0)[0]
    n_per = len(pos) * (1 + neg_ratio); steps = epochs * int(np.ceil(n_per / bs)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(neg_ratio) / 2, device=dev))
    mean = torch.tensor([0.5, 0.5, 0.5], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.25, 0.25, 0.5], device=dev).view(1, 3, 1, 1)
    def prep(xb, aug):
        x = (torch.from_numpy(xb).to(dev).float() / 255 - mean) / std
        if aug:
            if rng.random() < 0.5: x = x.flip(3)
            if rng.random() < 0.5: x = x.flip(2)
        return x
    net.train()
    for ep in range(epochs):
        idx = np.concatenate([pos, rng.choice(neg, min(len(neg), len(pos) * neg_ratio), replace=False)]); rng.shuffle(idx)
        for b in range(0, len(idx), bs):
            j = idx[b:b + bs]; loss = lossf(net(prep(Xtr[j], True)).squeeze(1), torch.from_numpy(ytr[j]).float().to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.eval(); out = []
    with torch.no_grad():
        for b in range(0, len(Xte), 512):
            out.append(torch.sigmoid(net(prep(Xte[b:b + 512], False)).squeeze(1)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--group-thr", type=float, default=0.85)
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cache", default="data/cache/hotspot_crops.npz")
    a = ap.parse_args()

    samples = load_train(a.train_root, "IR")
    V = np.stack([thumbnail_vec(s.image_path) for s in samples])
    gi = connected_components(csr_matrix((V @ V.T) >= a.group_thr), directed=False)[1]
    t0 = time.time(); C, F, Y, G = [], [], [], []
    for si, s in enumerate(samples):
        g = load_gray01(s.image_path); polys = [sh.points for sh in s.shapes]; med = np.median([Polygon(p).area for p in polys])
        cr, ft = crops_for(g, polys, a.size), thermal_features(g, polys)
        for k, (sh, p) in enumerate(zip(s.shapes, polys)):
            if sh.label == "hotspot" and Polygon(p).area < 0.5 * med: continue
            C.append(cr[k]); F.append(ft[k]); Y.append(int(sh.label == "hotspot")); G.append(gi[si])
    C, F, Y, G = np.stack(C), np.array(F), np.array(Y), np.array(G)
    print(f"rows {len(Y)} | hotspot {Y.sum()} | scene groups {G.max()+1} | crops {C.shape} built in {time.time()-t0:.0f}s", flush=True)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(F, Y, G))

    gbm = np.zeros(len(Y)); cnn = np.zeros(len(Y))
    for k, (tr, va) in enumerate(folds):
        t = time.time()
        gbm[va] = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, class_weight="balanced", random_state=0).fit(F[tr], Y[tr]).predict_proba(F[va])[:, 1]
        cnn[va] = train_predict(C[tr], Y[tr], C[va], a.device, a.epochs, seed=k)
        print(f"  fold {k}: held-out {len(va)} rows ({Y[va].sum()} hotspots) done in {time.time()-t:.0f}s", flush=True)
    print(f"\nout-of-fold, scene groups@{a.group_thr} ({G.max()+1} groups):")
    rk = lambda x: np.argsort(np.argsort(x)) / len(x)
    for name, p in (("GBM  (11 thermal features)", gbm), ("CNN  (ResNet18 on panel crops)", cnn), ("average of both (rank)", (rk(gbm) + rk(cnn)) / 2)):
        auc, ap_, f1 = metrics(Y, p); print(f"  {name:32s} AUC {auc:.3f} | AP {ap_:.3f} | best F1 {f1:.3f}")
    np.savez_compressed("data/cache/hotspot_oof.npz", y=Y, gbm=gbm, cnn=cnn, g=G)


if __name__ == "__main__":
    main()
