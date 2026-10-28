"""Binary hotspot/normal fine-tune of the external JEFFNet panel classifier (ViT-B/16 JEPA + EfficientNetV2-S, pretrained on InfraredSolarModules single-module IR crops).

Same panel crops and training sampler as panel_cls2.py (site-balanced real hotspots, residual-transplant synthetic hotspots, hard normals, decoys; resolution / misalignment / photometric aug),
but the network is JEFFNet with its 12-class head replaced by a 1-logit head, fed exactly like its pretraining (grey crop replicated to RGB, 224x224, ImageNet normalisation).
Staged fine-tuning as in the JEFFNet paper: the ViT branch is frozen for --freeze-steps, then everything trains (ViT lr 1e-5, rest --lr).  Train labels only.

    python scripts/pipeline/panel_cls_jeff.py cv --device cuda:0          # grouped 5-fold CV (strict site groups) on train
    python scripts/pipeline/panel_cls_jeff.py train --name pcj1 --device cuda:0
    python scripts/pipeline/panel_cls_jeff.py predict --name pcj1 --device cuda:0   -> outputs/predictions/panel_cls_pcj1.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, "scripts/analysis"); sys.path.insert(0, "/tmp2/richard/jeffnet_src")
import panel_cls as base  # noqa: E402
from panel_cls import CK, load  # noqa: E402
from panel_cls2 import HardSampler  # noqa: E402

JCK = "data/external/jeffnet/fusion_vit-b_effv2s_staged-finetune_10epoch-ISM_1428/best_model.pt"


def build_net():
    import StoP.src.deit as deit
    import jeffnet_model as jt
    ck = torch.load(JCK, map_location="cpu", weights_only=False)
    m = jt.FusionVitEff(deit.__dict__["deit_base"](img_size=[224], patch_size=16, predictor_embed_dim=384), num_classes=len(ck["class_names"])); m.load_state_dict(ck["model_state_dict"])
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, 1); return m


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_input(c):
    x = (c.clamp(0, 255) / 255).unsqueeze(1).repeat(1, 3, 1, 1); x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def fit(sampler, steps, bs, dev, lr, freeze_steps, log=200):
    net = build_net().to(dev); vit = list(net.vit.parameters()); vit_ids = {id(p) for p in vit}; rest = [p for p in net.parameters() if id(p) not in vit_ids]
    opt = torch.optim.AdamW([{"params": rest, "lr": lr}, {"params": vit, "lr": 1e-5}], weight_decay=1e-4); scaler = torch.amp.GradScaler()
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, 1e-5], total_steps=steps, pct_start=0.1)
    for st in range(steps):
        frozen = st < freeze_steps
        for p in vit: p.requires_grad_(not frozen)
        net.train(); net.vit.eval() if frozen else None
        c, x, y = sampler.batch(bs)
        with torch.autocast("cuda", dtype=torch.float16): loss = F.binary_cross_entropy_with_logits(net(to_input(c)).squeeze(1).float(), y)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
        if (st + 1) % log == 0: print(f"  step {st + 1}/{steps} loss {loss.item():.3f}{' (ViT frozen)' if frozen else ''}", flush=True)
    return net.eval()


@torch.no_grad()
def score(net, crops, dev, bs=256):
    out = []
    for b in range(0, len(crops), bs):
        c = torch.from_numpy(crops[b:b + bs]).float().to(dev)
        with torch.autocast("cuda", dtype=torch.float16): out.append(torch.sigmoid(net(to_input(c)).squeeze(1).float()).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["cv", "train", "predict"]); ap.add_argument("--name", default="pcj1"); ap.add_argument("--steps", type=int, default=2500); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--freeze-steps", type=int, default=500); ap.add_argument("--mix", type=float, nargs=5, default=[0.15, 0.30, 0.15, 0.25, 0.15])
    ap.add_argument("--data-suffix", default="_n"); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args(); torch.manual_seed(a.seed); base.SUFFIX = a.data_suffix
    if a.mode == "predict":
        net = build_net().to(a.device); net.load_state_dict(torch.load(CK / f"{a.name}.pt")); net.eval(); c, _, rows = load("test"); p = score(net, c, a.device)
        np.savez_compressed(f"outputs/predictions/panel_cls_{a.name}.npz", p=p, rows=json.dumps(rows)); dom = np.array([r["domain"] for r in rows])
        print(f"test {len(p)} panels; p>=0.5: {(p >= 0.5).sum()} (false-colour {((p >= 0.5) & (dom == 'false-colour')).sum()}, grey {((p >= 0.5) & (dom == 'grey')).sum()})"); return
    crops, ctx, rows = load("train"); N = len(rows)
    if a.mode == "train":
        net = fit(HardSampler(crops, ctx, rows, np.arange(N), a.device, a.mix, 0.8), a.steps, a.bs, a.device, a.lr, a.freeze_steps); CK.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), CK / f"{a.name}.pt"); print("saved", CK / f"{a.name}.pt"); return
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    g = np.array([r["group"] for r in rows]); lab = np.array([r["label"] for r in rows]); typ = np.array([r["type"] for r in rows]); P = np.full(N, np.nan)
    for f, (tr, te) in enumerate(GroupKFold(3).split(np.zeros(N), lab, g)):
        if lab[tr].sum() == 0 or lab[te].sum() == 0: continue
        net = fit(HardSampler(crops, ctx, rows, tr, a.device, a.mix, 0.8), a.steps, a.bs, a.device, a.lr, a.freeze_steps, log=10**9); P[te] = score(net, crops[te], a.device); del net; torch.cuda.empty_cache()
        print(f"fold {f}: AUROC {roc_auc_score(lab[te], P[te]):.3f} AP {average_precision_score(lab[te], P[te]):.3f} (test groups with hotspots {sorted(set(g[te][lab[te] == 1]))})", flush=True)
    m = ~np.isnan(P); print(f"grouped CV: AUROC {roc_auc_score(lab[m], P[m]):.3f} AP {average_precision_score(lab[m], P[m]):.3f}")
    for t in ("point", "spread", "area"):
        s = m & ((typ == t) | (lab == 0)); print(f"  {t}: AUROC {roc_auc_score(lab[s], P[s]):.3f}")


if __name__ == "__main__":
    main()
