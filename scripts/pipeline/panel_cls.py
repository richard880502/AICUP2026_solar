"""Stage-2 panel classifier: P(hotspot) for a rectified panel crop given the median of its neighbour panels.

Input (3 channels, 80x48, upsampled x2 for the backbone): crop, neighbour median, crop - neighbour median.  Backbone: ImageNet ResNet18.
Every batch mixes (fractions --mix): real hotspots (sampled so that each strict group weighs the same - the dense-scene hotspot is ONE physical panel),
synthetic hotspots (a real hotspot's residual "crop - its neighbour median", flipped and scaled by a random gain, added to a normal panel),
real normal panels, and decoys (a NORMAL panel's residual added to another normal panel, label 0, so that the pasting itself carries no label).
GPU augmentation, applied per sample: joint flips, resolution loss (shrink to 25-100 %% and back), misalignment of the crop only (translate / scale /
rotate, as with predicted quads), joint brightness / contrast / gamma, noise.

    python scripts/pipeline/panel_cls.py cv --folds 5                 # grouped CV (strict groups): AUROC / AP per hotspot type
    python scripts/pipeline/panel_cls.py train --name pc_v1           # all train panels -> outputs/checkpoints/panel_cls/pc_v1.pt
    python scripts/pipeline/panel_cls.py predict --name pc_v1         # scores for data/cache/panel_cls/test.npz -> outputs/predictions/panel_cls_pc_v1.npz
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

D = Path("data/cache/panel_cls"); CK = Path("outputs/checkpoints/panel_cls"); H, W = 80, 48


SUFFIX = ""


def load(split):
    z = np.load(D / f"{split}{SUFFIX}.npz", allow_pickle=True); return z["crops"], z["ctx"], json.loads(str(z["rows"]))


class Net(nn.Module):
    def __init__(self):
        super().__init__(); m = torchvision.models.resnet18(); m.load_state_dict(torch.load(Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"))
        m.fc = nn.Linear(512, 1); self.m = m
    def forward(self, x): return self.m(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)).squeeze(1)


def to_input(c, x):
    """uint8-range float tensors (B,H,W) -> normalised 3-channel input."""
    return torch.stack([(c - 128) / 64, (x - 128) / 64, (c - x) / 32], 1)


class Sampler:
    def __init__(self, crops, ctx, rows, idx, dev, mix):
        self.c = torch.from_numpy(crops[idx]).float().to(dev); self.x = torch.from_numpy(ctx[idx]).float().to(dev); r = [rows[i] for i in idx]
        lab = np.array([q["label"] for q in r]); self.pos = np.where(lab == 1)[0]; self.neg = np.where(lab == 0)[0]; g = np.array([q["group"] for q in r])
        w = np.array([1.0 / (g[self.pos] == g[i]).sum() for i in self.pos]); self.pw = w / w.sum(); self.dev = dev; self.mix = np.asarray(mix) / np.sum(mix)
        self.res_pos = self.c[self.pos] - self.x[self.pos]; self.res_neg = self.c[self.neg] - self.x[self.neg]; self.rng = np.random.default_rng(0)
        print(f"sampler: {len(self.pos)} hotspots ({len(set(g[self.pos]))} groups), {len(self.neg)} normal panels", flush=True)

    def batch(self, n):
        k = self.rng.multinomial(n, self.mix); dev = self.dev; C, X, Y = [], [], []
        i = torch.from_numpy(self.rng.choice(len(self.pos), k[0], p=self.pw)).to(dev); C.append(self.c[self.pos][i]); X.append(self.x[self.pos][i]); Y.append(torch.ones(k[0], device=dev))
        for kk, res, lab in ((k[1], self.res_pos, 1.0), (k[3], self.res_neg, 0.0)):
            t = torch.from_numpy(self.rng.choice(len(self.neg), kk)).to(dev); j = torch.from_numpy(self.rng.choice(len(res), kk)).to(dev); r = res[j]
            r = torch.where(torch.rand(kk, 1, 1, device=dev) < 0.5, r.flip(2), r); r = torch.where(torch.rand(kk, 1, 1, device=dev) < 0.5, r.flip(1), r)
            gain = torch.empty(kk, 1, 1, device=dev).uniform_(0.6, 1.4); C.append((self.c[self.neg][t] + r * gain).clamp(0, 255)); X.append(self.x[self.neg][t]); Y.append(torch.full((kk,), lab, device=dev))
        t = torch.from_numpy(self.rng.choice(len(self.neg), k[2])).to(dev); C.append(self.c[self.neg][t]); X.append(self.x[self.neg][t]); Y.append(torch.zeros(k[2], device=dev))
        return augment(torch.cat(C), torch.cat(X)) + (torch.cat(Y),)


def augment(c, x):
    B, dev = len(c), c.device; f = torch.rand(B, device=dev)
    for dim, p in ((2, 0.5), (1, 0.5)):
        m = (torch.rand(B, 1, 1, device=dev) < p); c = torch.where(m, c.flip(dim), c); x = torch.where(m, x.flip(dim), x)
    out_c, out_x = c.clone(), x.clone()  # resolution loss, a few scale bins per batch
    for b, (lo, hi) in enumerate(((0.25, 0.45), (0.45, 0.7), (0.7, 1.0))):  # each sample: one bin with p 0.2, none with p 0.4
        m = (f >= 0.2 * b) & (f < 0.2 * (b + 1))
        if m.any():
            s = (lo + hi) / 2; h, w = max(8, round(H * s)), max(5, round(W * s))
            for src, dst in ((c, out_c), (x, out_x)):
                dst[m] = F.interpolate(F.interpolate(src[m].unsqueeze(1), size=(h, w), mode="area"), size=(H, W), mode="bilinear", align_corners=False).squeeze(1)
    c, x = out_c, out_x
    m = torch.rand(B, device=dev) < 0.7  # crop-only misalignment
    if m.any():
        n = int(m.sum()); a = torch.empty(n, device=dev).uniform_(-3, 3) * math.pi / 180; s = torch.empty(n, device=dev).uniform_(0.94, 1.06)
        th = torch.zeros(n, 2, 3, device=dev); th[:, 0, 0] = torch.cos(a) * s; th[:, 0, 1] = -torch.sin(a) * s * H / W; th[:, 1, 0] = torch.sin(a) * s * W / H; th[:, 1, 1] = torch.cos(a) * s
        th[:, 0, 2] = torch.empty(n, device=dev).uniform_(-2, 2) * 2 / W; th[:, 1, 2] = torch.empty(n, device=dev).uniform_(-2, 2) * 2 / H
        g = F.affine_grid(th, (n, 1, H, W), align_corners=False); c[m] = F.grid_sample(c[m].unsqueeze(1), g, padding_mode="border", align_corners=False).squeeze(1)
    gain = torch.empty(B, 1, 1, device=dev).uniform_(0.55, 1.8); off = torch.empty(B, 1, 1, device=dev).uniform_(-25, 25); mu = x.mean((1, 2), keepdim=True)
    c = (c - mu) * gain + mu + off; x = (x - mu) * gain + mu + off
    gam = torch.empty(B, 1, 1, device=dev).uniform_(0.8, 1.25); c = 255 * (c.clamp(0, 255) / 255) ** gam; x = 255 * (x.clamp(0, 255) / 255) ** gam
    c = c + torch.randn_like(c) * torch.empty(B, 1, 1, device=dev).uniform_(0, 4)
    return c.clamp(0, 255), x.clamp(0, 255)


def fit(sampler, steps, bs, dev, log_every=200):
    net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.1)
    for st in range(steps):
        c, x, y = sampler.batch(bs); loss = F.binary_cross_entropy_with_logits(net(to_input(c, x)), y); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if (st + 1) % log_every == 0: print(f"  step {st + 1}/{steps} loss {loss.item():.3f}", flush=True)
    return net.eval()


@torch.no_grad()
def score(net, crops, ctx, dev, bs=1024):
    out = []
    for b in range(0, len(crops), bs):
        c = torch.from_numpy(crops[b:b + bs]).float().to(dev); x = torch.from_numpy(ctx[b:b + bs]).float().to(dev); out.append(torch.sigmoid(net(to_input(c, x))).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["cv", "train", "predict"]); ap.add_argument("--name", default="pc_v1"); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--bs", type=int, default=256); ap.add_argument("--mix", type=float, nargs=4, default=[0.2, 0.3, 0.25, 0.25], help="real hot, synthetic hot, real normal, decoy")
    ap.add_argument("--device", default="cuda:1"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--data-suffix", default="", help="_n = per-image contrast-normalised crops"); a = ap.parse_args(); torch.manual_seed(a.seed); global SUFFIX; SUFFIX = a.data_suffix
    if a.mode == "predict":
        net = Net().to(a.device); net.load_state_dict(torch.load(CK / f"{a.name}.pt")); net.eval(); c, x, rows = load("test"); p = score(net, c, x, a.device)
        Path("outputs/predictions").mkdir(exist_ok=True); np.savez_compressed(f"outputs/predictions/panel_cls_{a.name}.npz", p=p, rows=json.dumps(rows))
        dom = np.array([r["domain"] for r in rows]); print(f"test {len(p)} panels; p>=0.5: {(p >= 0.5).sum()} (false-colour {((p >= 0.5) & (dom == 'false-colour')).sum()}); p>=0.9: {(p >= 0.9).sum()}; top-1700 threshold {np.sort(p)[::-1][1699]:.3f}")
        return
    crops, ctx, rows = load("train"); N = len(rows)
    if a.mode == "train":
        net = fit(Sampler(crops, ctx, rows, np.arange(N), a.device, a.mix), a.steps, a.bs, a.device); CK.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), CK / f"{a.name}.pt"); print("saved", CK / f"{a.name}.pt"); return
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    g = np.array([r["group"] for r in rows]); lab = np.array([r["label"] for r in rows]); typ = np.array([r["type"] for r in rows]); P = np.zeros(N)
    for f, (tr, te) in enumerate(GroupKFold(a.folds).split(np.zeros(N), lab, g)):
        if lab[tr].sum() == 0 or lab[te].sum() == 0: print(f"fold {f}: skipped (no hotspot on one side)"); continue
        print(f"fold {f}: train {len(tr)} ({lab[tr].sum()} hot), test {len(te)} ({lab[te].sum()} hot, groups {sorted(set(g[te][lab[te] == 1]))})", flush=True)
        P[te] = score(fit(Sampler(crops, ctx, rows, tr, a.device, a.mix), a.steps, a.bs, a.device, log_every=10**9), crops[te], ctx[te], a.device)
        print(f"  fold AUROC {roc_auc_score(lab[te], P[te]):.3f} AP {average_precision_score(lab[te], P[te]):.3f}", flush=True)
    print(f"overall grouped CV: AUROC {roc_auc_score(lab, P):.3f}, AP {average_precision_score(lab, P):.3f} (hotspot rate {lab.mean():.3f})")
    for t in ("point", "spread", "area"):
        s = (typ == t) | (lab == 0); print(f"  {t:6s}: AUROC {roc_auc_score(lab[s], P[s]):.3f} AP {average_precision_score(lab[s], P[s]):.3f} (n={(typ == t).sum()})")


if __name__ == "__main__":
    main()
