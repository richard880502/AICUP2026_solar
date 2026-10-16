"""Stage-2 panel classifier v3: DOMAIN-INVARIANT input + hard-negative mining.  (panel_cls.py is v1/v2; this reuses its sampler / augmentation / network.)

Why: every earlier model memorised the look of the few hotspot panels it saw.  What generalises (zero-parameter rule: train AUROC 0.97-0.99 over 20 sites) is the LOCAL anomaly relative to the
neighbour panels.  So the network never sees the panel itself, only
    hp   = (panel - neighbour median) - heavy low-pass          (no whole-panel / column gradients)
    ch0 = hp / 20 (grey levels, clipped)   ch1 = hp / robust-std of the panel (clipped)   ch2 = relu(hp / 20)
and trains with HARD NEGATIVES: normal panels whose local-anomaly score is high (junction-box dots, edge glare, reflections) are over-sampled, because those are exactly what an anomaly rule
flags wrongly (rule AP only ~0.6).  Positives: real hotspots (site-balanced), synthetic residual transplants (gain jitter); decoys: a normal residual pasted on another normal panel (label 0).

    python scripts/pipeline/panel_cls2.py train --name pc_v3 --device cuda:1
    python scripts/pipeline/panel_cls2.py predict --name pc_v3 --device cuda:1     -> outputs/predictions/panel_cls_pc_v3.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "scripts/pipeline")
import panel_cls as base  # noqa: E402
from panel_cls import CK, H, W, Net, Sampler, augment, load  # noqa: E402

base.SUFFIX = "_n"


def lowpass(r):
    return F.interpolate(F.interpolate(r.unsqueeze(1), size=(8, 5), mode="area"), size=r.shape[1:], mode="bilinear", align_corners=False).squeeze(1)


REP = "hp"


def rep(c, x):
    r = c - x
    if REP == "resid":  # panel minus neighbour median only: best domain-invariance / discriminability trade-off in representation_study.py
        return torch.stack([(r / 32).clamp(-3, 3), F.relu(r / 32).clamp(0, 3), F.relu((r - 10) / 32).clamp(0, 3)], 1)
    hp = r - lowpass(r); inner = hp[:, 6:-6, 5:-5].flatten(1); sd = (1.4826 * inner.abs().median(1).values).clamp(min=1.5)[:, None, None]
    return torch.stack([(hp / 20).clamp(-3, 3), (hp / sd / 4).clamp(-3, 3), F.relu(hp / 20).clamp(0, 3)], 1)


def anomaly(c, x):
    r = c - x; hp = (r - lowpass(r))[:, 6:-6, 5:-5].flatten(1); return hp.topk(40, dim=1).values.mean(1)


class HardSampler(Sampler):
    def __init__(self, crops, ctx, rows, idx, dev, mix, hard_q):
        super().__init__(crops, ctx, rows, idx, dev, mix[:4] if len(mix) > 4 else mix); self.mix5 = np.asarray(mix, float) / np.sum(mix)
        with torch.no_grad(): a = torch.cat([anomaly(self.c[self.neg][b:b + 2048], self.x[self.neg][b:b + 2048]) for b in range(0, len(self.neg), 2048)])
        thr = torch.quantile(a, hard_q); self.hard = np.where((a >= thr).cpu().numpy())[0]; print(f"hard negatives: {len(self.hard)} of {len(self.neg)} normal panels (anomaly >= {float(thr):.1f})", flush=True)

    def batch(self, n):
        k = self.rng.multinomial(n, self.mix5); dev = self.dev; C, X, Y = [], [], []; cn, xn = self.c[self.neg], self.x[self.neg]
        i = torch.from_numpy(self.rng.choice(len(self.pos), k[0], p=self.pw)).to(dev); C.append(self.c[self.pos][i]); X.append(self.x[self.pos][i]); Y.append(torch.ones(k[0], device=dev))
        t = torch.from_numpy(self.rng.choice(len(self.neg), k[1])).to(dev); j = torch.from_numpy(self.rng.choice(len(self.res_pos), k[1])).to(dev); r = self.res_pos[j]
        r = torch.where(torch.rand(k[1], 1, 1, device=dev) < 0.5, r.flip(2), r); r = torch.where(torch.rand(k[1], 1, 1, device=dev) < 0.5, r.flip(1), r)
        C.append((cn[t] + r * torch.empty(k[1], 1, 1, device=dev).uniform_(0.6, 1.4)).clamp(0, 255)); X.append(xn[t]); Y.append(torch.ones(k[1], device=dev))
        t = torch.from_numpy(self.rng.choice(len(self.neg), k[2])).to(dev); C.append(cn[t]); X.append(xn[t]); Y.append(torch.zeros(k[2], device=dev))
        t = torch.from_numpy(self.hard[self.rng.choice(len(self.hard), k[3])]).to(dev); C.append(cn[t]); X.append(xn[t]); Y.append(torch.zeros(k[3], device=dev))
        t = torch.from_numpy(self.rng.choice(len(self.neg), k[4])).to(dev); j = torch.from_numpy(self.rng.choice(len(self.res_neg), k[4])).to(dev); r = self.res_neg[j]
        C.append((cn[t] + r * torch.empty(k[4], 1, 1, device=dev).uniform_(0.6, 1.4)).clamp(0, 255)); X.append(xn[t]); Y.append(torch.zeros(k[4], device=dev))
        return augment(torch.cat(C), torch.cat(X)) + (torch.cat(Y),)


@torch.no_grad()
def score(net, crops, ctx, dev, bs=1024):
    out = []
    for b in range(0, len(crops), bs):
        c = torch.from_numpy(crops[b:b + bs]).float().to(dev); x = torch.from_numpy(ctx[b:b + bs]).float().to(dev); out.append(torch.sigmoid(net(rep(c, x))).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["train", "predict"]); ap.add_argument("--name", default="pc_v3"); ap.add_argument("--steps", type=int, default=4000); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--mix", type=float, nargs=5, default=[0.15, 0.30, 0.15, 0.25, 0.15], help="real hot, synthetic hot, real normal, HARD normal, decoy"); ap.add_argument("--hard-q", type=float, default=0.8)
    ap.add_argument("--device", default="cuda:1"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--rep", choices=["hp", "resid"], default="hp"); a = ap.parse_args(); torch.manual_seed(a.seed); globals()["REP"] = a.rep
    if a.mode == "predict":
        net = Net().to(a.device); net.load_state_dict(torch.load(CK / f"{a.name}.pt")); net.eval(); c, x, rows = load("test"); p = score(net, c, x, a.device)
        Path("outputs/predictions").mkdir(exist_ok=True); np.savez_compressed(f"outputs/predictions/panel_cls_{a.name}.npz", p=p, rows=json.dumps(rows)); print(f"test {len(p)} panels; p>=0.5: {(p >= 0.5).sum()}; top-746 threshold {np.sort(p)[::-1][745]:.3f}"); return
    crops, ctx, rows = load("train"); sampler = HardSampler(crops, ctx, rows, np.arange(len(rows)), a.device, a.mix, a.hard_q)
    net = Net().to(a.device); opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=a.steps, pct_start=0.1)
    for st in range(a.steps):
        c, x, y = sampler.batch(a.bs); loss = F.binary_cross_entropy_with_logits(net(rep(c, x)), y); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if (st + 1) % 500 == 0: print(f"  step {st + 1}/{a.steps} loss {loss.item():.3f}", flush=True)
    CK.mkdir(parents=True, exist_ok=True); torch.save(net.eval().state_dict(), CK / f"{a.name}.pt"); print("saved", CK / f"{a.name}.pt")


if __name__ == "__main__":
    main()
