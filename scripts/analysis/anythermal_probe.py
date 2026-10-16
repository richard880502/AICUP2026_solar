"""Probe AnyThermal (theairlabcmu/AnyThermal: DINOv2 ViT-B/14 distilled on RGB-thermal pairs; frozen feature extractor) vs DINOv3 on our panel crops - same protocol as imagebind_thermal_probe.py:
  domain AUC     train panels vs test grey / false-colour (logistic, grouped by image; 0.5 = same domain)
  hotspot AUROC  logistic probe hotspot vs normal on train panels, grouped CV over strict site groups
Then a logistic probe on ALL train panels scores every test panel -> outputs/predictions/panel_cls_anythermal.npz (for analysis/proxy_eval.py).  Train labels only.
    python scripts/analysis/anythermal_probe.py --device cuda:0
"""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "scripts/analysis"); sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, ".")
MEAN = [0.48145466, 0.4578275, 0.40821073]; STD = [0.26862954, 0.26130258, 0.27577711]


@torch.no_grad()
def embed(crops, dev, bs=256):
    from transformers import Dinov2Model
    m = Dinov2Model.from_pretrained("data/external/anythermal").to(dev).eval().half(); mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1); std = torch.tensor(STD, device=dev).view(1, 3, 1, 1); out = []
    for b in range(0, len(crops), bs):
        x = torch.from_numpy(crops[b:b + bs]).float().to(dev).div(255).unsqueeze(1).repeat(1, 3, 1, 1); x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        h = m(pixel_values=((x - mean) / std).half()).last_hidden_state; out.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy())
    e = np.concatenate(out); return e / np.linalg.norm(e, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--data-suffix", default="_n"); a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    zt = np.load(f"data/cache/panel_cls/train{a.data_suffix}.npz", allow_pickle=True); rt = json.loads(str(zt["rows"])); ze = np.load(f"data/cache/panel_cls/test{a.data_suffix}.npz", allow_pickle=True); re_ = json.loads(str(ze["rows"]))
    Et = embed(zt["crops"], a.device); Ee = embed(ze["crops"], a.device); y = np.array([r["label"] for r in rt]); g = np.array([r["group"] for r in rt]); typ = np.array([r["type"] for r in rt])
    rng = np.random.default_rng(0); dom = np.array([r["domain"] for r in re_]); nor = rng.choice(np.where(y == 0)[0], 4000, replace=False); ti = np.concatenate([np.where(y == 1)[0], nor])
    for d in ("grey", "false-colour"):
        di = rng.choice(np.where(dom == d)[0], 3000, replace=False); X = np.concatenate([Et[ti], Ee[di]]); yy = np.r_[np.zeros(len(ti)), np.ones(len(di))]; grp = np.r_[[rt[i]["img"] for i in ti], [re_[i]["key"] for i in di]]
        p = cross_val_predict(LogisticRegression(max_iter=3000, C=0.5), X, yy, cv=GroupKFold(5), groups=grp, method="predict_proba")[:, 1]; print(f"domain AUC train vs test {d:13s}: {roc_auc_score(yy, p):.3f}", flush=True)
    clf = lambda: LogisticRegression(max_iter=4000, C=0.5, class_weight="balanced")
    P = cross_val_predict(clf(), Et[ti], y[ti], cv=GroupKFold(5), groups=g[ti], method="predict_proba")[:, 1]
    print(f"hotspot probe (grouped CV): AUROC {roc_auc_score(y[ti], P):.3f} AP {average_precision_score(y[ti], P):.3f} | " + " ".join(f"{t} {roc_auc_score(y[ti][(typ[ti] == t) | (y[ti] == 0)], P[(typ[ti] == t) | (y[ti] == 0)]):.3f}" for t in ("point", "spread", "area")))
    full = clf().fit(Et[ti], y[ti]); pe = full.predict_proba(Ee)[:, 1]; np.savez_compressed("outputs/predictions/panel_cls_anythermal.npz", p=pe, rows=json.dumps(re_))
    print(f"test probe p>=0.5: {(pe >= 0.5).sum()} (false-colour {((pe >= 0.5) & (dom == 'false-colour')).sum()}, grey {((pe >= 0.5) & (dom == 'grey')).sum()})")


if __name__ == "__main__":
    main()
