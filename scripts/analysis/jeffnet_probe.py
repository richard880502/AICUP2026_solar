"""Probe the external JEFFNet panel classifier (ViT-B/16 JEPA + EfficientNetV2-S fusion, trained on InfraredSolarModules: single-module IR crops, 12 classes) as a per-panel hotspot scorer.
No training on our data.  Each rectified panel crop (data/cache/panel_cls/{train,test}[_n].npz, 80x48 portrait) is resized to 224x224 RGB (grey replicated, ImageNet normalisation, as in JEFFNet's eval
transform).  Score variants:  1 - P(No-Anomaly)  and  P(hotspot-like) = P(Cell)+P(Cell-Multi)+P(Hot-Spot)+P(Hot-Spot-Multi)+P(Diode)+P(Diode-Multi).
TRAIN: AUROC / AP vs real labels (all, per type, per site group).  TEST: scores saved as outputs/predictions/panel_cls_jeff_*.npz for analysis/proxy_eval.py.

    python scripts/analysis/jeffnet_probe.py --device cuda:0 [--data-suffix _n]
"""
import argparse
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/tmp2/richard/jeffnet_src")
CK = "data/external/jeffnet/fusion_vit-b_effv2s_staged-finetune_10epoch-ISM_1428/best_model.pt"


def build(device):
    import StoP.src.deit as deit
    import jeffnet_model as jt  # FusionVitEff copied out of JEFFNet's train.py (which runs training at import time)
    ck = torch.load(CK, map_location="cpu", weights_only=False); names = ck["class_names"]
    enc = deit.__dict__["deit_base"](img_size=[224], patch_size=16, predictor_embed_dim=384)
    m = jt.FusionVitEff(enc, num_classes=len(names)); print(m.load_state_dict(ck["model_state_dict"], strict=True)); return m.to(device).eval(), names


@torch.no_grad()
def probs(m, crops, device, bs=128):
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1); out = []
    for b in range(0, len(crops), bs):
        x = torch.from_numpy(crops[b:b + bs]).float().to(device).div(255).unsqueeze(1).repeat(1, 3, 1, 1); x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16): lg = m((x - mean) / std)
        out.append(lg.float().softmax(1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--data-suffix", default=""); a = ap.parse_args()
    from sklearn.metrics import average_precision_score, roc_auc_score
    m, names = build(a.device); hot = [names.index(n) for n in ("Cell", "Cell-Multi", "Hot-Spot", "Hot-Spot-Multi", "Diode", "Diode-Multi")]; na = names.index("No-Anomaly")
    z = np.load(f"data/cache/panel_cls/train{a.data_suffix}.npz", allow_pickle=True); rows = json.loads(str(z["rows"])); y = np.array([r["label"] for r in rows]); typ = np.array([r["type"] for r in rows]); g = np.array([r["group"] for r in rows])
    P = probs(m, z["crops"], a.device); s1 = 1 - P[:, na]; s2 = P[:, hot].sum(1)
    print(f"TRAIN{a.data_suffix} panels {len(y)} hot {y.sum()} | predicted class share: " + ", ".join(f"{n} {np.mean(P.argmax(1) == i):.1%}" for i, n in enumerate(names) if np.mean(P.argmax(1) == i) > 0.005))
    for nm, s in (("1-P(No-Anomaly)", s1), ("P(hot-like)", s2)):
        per = [roc_auc_score(y[(typ == t) | (y == 0)], s[(typ == t) | (y == 0)]) for t in ("point", "spread", "area")]
        grp = [roc_auc_score(y[(g == k) | (y == 0)], s[(g == k) | (y == 0)]) for k in sorted(set(g[y == 1]))]
        print(f"  {nm:16s} AUROC {roc_auc_score(y, s):.3f} AP {average_precision_score(y, s):.3f} | point/spread/area {per[0]:.3f}/{per[1]:.3f}/{per[2]:.3f} | site-group median AUROC {np.median(grp):.3f} (min {min(grp):.3f})")
    zt = np.load(f"data/cache/panel_cls/test{a.data_suffix}.npz", allow_pickle=True); rt = json.loads(str(zt["rows"])); Pt = probs(m, zt["crops"], a.device); tag = a.data_suffix.strip("_") or "raw"
    np.savez_compressed(f"outputs/predictions/panel_cls_jeff_{tag}_notnormal.npz", p=1 - Pt[:, na], rows=json.dumps(rt)); np.savez_compressed(f"outputs/predictions/panel_cls_jeff_{tag}_hot.npz", p=Pt[:, hot].sum(1), rows=json.dumps(rt))
    dom = np.array([r["domain"] for r in rt]); print(f"TEST predicted non-normal share: false-colour {np.mean(Pt[dom == 'false-colour'].argmax(1) != na):.1%} | grey {np.mean(Pt[dom == 'grey'].argmax(1) != na):.1%}")


if __name__ == "__main__":
    main()
