"""Probe: does the ImageBind THERMAL encoder describe PV panels better than DINOv3?  (frozen features, no training)

Same panel crops (data/cache/panel_cls/{train,test}.npz, 80x48, long side vertical) through both encoders; per encoder:
  domain AUC     logistic regression train vs test grey / false-colour, 5-fold grouped by image (1.0 = trivially separable, 0.5 = same domain)
  hotspot AUROC  logistic regression hotspot vs normal on train panels, grouped CV over the strict scene groups
Crops are reflect-padded to a square, resized to 224 and scaled to [0,1] -> (x - 0.5) / 0.5 for ImageBind (the exact thermal normalisation of the release is an assumption).

    PYTHONPATH=/tmp2/richard/imagebind_work/ImageBind python scripts/analysis/imagebind_thermal_probe.py --device 1
"""
import argparse
import json
import sys

import cv2
import numpy as np
import torch

sys.path.append("/tmp2/richard/imagebind_work/pylibs"); sys.path.insert(0, "scripts/analysis"); sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, ".")
from panel_feature_space import dino_embed  # noqa: E402

CKPT = "/tmp2/richard/models/imagebind/imagebind_huge.pth"


def to_square(c, size=224):
    p = cv2.copyMakeBorder(c, 0, 0, (c.shape[0] - c.shape[1]) // 2, (c.shape[0] - c.shape[1]) - (c.shape[0] - c.shape[1]) // 2, cv2.BORDER_REFLECT)
    return cv2.resize(p, (size, size), interpolation=cv2.INTER_CUBIC)


@torch.no_grad()
def ib_embed(crops, dev):
    from imagebind.models import imagebind_model
    m = imagebind_model.imagebind_huge(pretrained=False); print(m.load_state_dict(torch.load(CKPT, map_location="cpu"), strict=True)); m = m.to(dev).eval(); out = []
    for b in range(0, len(crops), 64):
        x = torch.from_numpy(np.stack([to_square(c) for c in crops[b:b + 64]])).float().div(255).sub(0.5).div(0.5).unsqueeze(1).to(dev)
        out.append(m({imagebind_model.ModalityType.THERMAL: x})[imagebind_model.ModalityType.THERMAL].float().cpu().numpy())
    e = np.concatenate(out); return e / np.linalg.norm(e, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="1"); ap.add_argument("--n-norm", type=int, default=3000); a = ap.parse_args(); dev = f"cuda:{a.device}"
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    zt = np.load("data/cache/panel_cls/train.npz", allow_pickle=True); rt = json.loads(str(zt["rows"])); ze = np.load("data/cache/panel_cls/test.npz", allow_pickle=True); re_ = json.loads(str(ze["rows"]))
    rng = np.random.default_rng(0); lab = np.array([r["label"] for r in rt]); hot = np.where(lab == 1)[0]; nor = rng.choice(np.where(lab == 0)[0], a.n_norm, replace=False); ti = np.concatenate([hot, nor])
    dom = np.array([r["domain"] for r in re_]); fi = rng.choice(np.where(dom == "false-colour")[0], 3000, replace=False); gi = rng.choice(np.where(dom == "grey")[0], 3000, replace=False)
    crops = np.concatenate([zt["crops"][ti], ze["crops"][fi], ze["crops"][gi]]); g_train = np.array([rt[i]["group"] for i in ti]); img = np.array([rt[i]["img"] for i in ti] + [re_[i]["key"] for i in fi] + [re_[i]["key"] for i in gi])
    nT, nF = len(ti), len(fi); y_hot = lab[ti]; typ = np.array([rt[i]["type"] for i in ti])
    for name, emb in (("DINOv3", lambda c: dino_embed(c, dev)), ("ImageBind thermal", lambda c: ib_embed(c, dev))):
        E = emb(crops); print(f"\n{name}: embeddings {E.shape}", flush=True)
        for d, sl in (("test grey", slice(nT + nF, None)), ("test false-colour", slice(nT, nT + nF))):
            X = np.concatenate([E[:nT], E[sl]]); y = np.r_[np.zeros(nT), np.ones(len(E[sl]))]; grp = np.concatenate([img[:nT], img[sl]])
            p = cross_val_predict(LogisticRegression(max_iter=3000, C=0.5), X, y, cv=GroupKFold(5), groups=grp, method="predict_proba")[:, 1]; print(f"  domain AUC train vs {d:18s}: {roc_auc_score(y, p):.3f}")
        P = cross_val_predict(LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced"), E[:nT], y_hot, cv=GroupKFold(5), groups=g_train, method="predict_proba")[:, 1]
        print(f"  hotspot vs normal, grouped CV AUROC: {roc_auc_score(y_hot, P):.3f} | " + " ".join(f"{t} {roc_auc_score(y_hot[(typ == t) | (y_hot == 0)], P[(typ == t) | (y_hot == 0)]):.3f}" for t in ("point", "spread", "area")), flush=True)


if __name__ == "__main__":
    main()
