"""Unsupervised domain adaptation (UDA) of a hotspot classifier on FROZEN AnyThermal panel features.  Test images are used WITHOUT labels.

  feats   cache AnyThermal features of every train / test panel crop (normalised crops of data/cache/panel_cls/*_n.npz) for 3 views:
          the original, view A (resolution loss + gain/offset), view B (another random resolution loss + gamma)  -> data/cache/uda/{train,test}_feats.npz
  train   small network on the features:  g (1536 -> 256, the adapted feature)  ->  h (hotspot logit, TRAIN labels, site-balanced weights)
                                                                               ->  d (train-vs-test domain logit, through a gradient-reversal layer: DANN)
          + consistency: on TEST panels the hotspot probability of view A and view B must agree (MSE), + optional entropy minimisation on test.
  Monitoring: grouped split of the train sites (20 %) for hotspot AUROC; domain AUC of g-features (lower = better aligned).
  Output: outputs/predictions/panel_cls_<name>.npz  (test scores, for analysis/proxy_eval.py and score_candidate.py)

    python scripts/pipeline/uda_anythermal.py feats --device cuda:0
    python scripts/pipeline/uda_anythermal.py train --name uda1 --lam-dom 0.3 --lam-cons 1.0 --device cuda:0
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

C = Path("data/cache/uda"); MEAN = [0.48145466, 0.4578275, 0.40821073]; STD = [0.26862954, 0.26130258, 0.27577711]


def views(x, rng_seed):
    """x: (B,80,48) float crops 0..255 on GPU -> original, view A, view B."""
    g = torch.Generator(device=x.device).manual_seed(rng_seed); B = len(x); out = [x]
    for v in range(2):
        s = torch.empty(1, device=x.device).uniform_(0.3, 1.0, generator=g).item(); h, w = max(8, round(80 * s)), max(5, round(48 * s))
        y = F.interpolate(F.interpolate(x.unsqueeze(1), size=(h, w), mode="area"), size=(80, 48), mode="bilinear", align_corners=False).squeeze(1)
        mu = y.mean((1, 2), keepdim=True)
        if v == 0: y = (y - mu) * torch.empty(B, 1, 1, device=x.device).uniform_(0.6, 1.6, generator=g) + mu + torch.empty(B, 1, 1, device=x.device).uniform_(-25, 25, generator=g)
        else: y = 255 * (y.clamp(0, 255) / 255) ** torch.empty(B, 1, 1, device=x.device).uniform_(0.7, 1.4, generator=g)
        out.append(y.clamp(0, 255))
    return out


@torch.no_grad()
def feats(a):
    from transformers import Dinov2Model
    m = Dinov2Model.from_pretrained("data/external/anythermal").to(a.device).eval().half(); mean = torch.tensor(MEAN, device=a.device).view(1, 3, 1, 1); std = torch.tensor(STD, device=a.device).view(1, 3, 1, 1); C.mkdir(parents=True, exist_ok=True)
    def emb(x):
        x = F.interpolate((x / 255).unsqueeze(1).repeat(1, 3, 1, 1), size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        h = m(pixel_values=((x - mean) / std).half()).last_hidden_state; return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy()
    for split in ("train", "test"):
        z = np.load(f"data/cache/panel_cls/{split}_n.npz", allow_pickle=True); cr = z["crops"]; outs = [[], [], []]
        for b in range(0, len(cr), 192):
            x = torch.from_numpy(cr[b:b + 192]).float().to(a.device)
            for k, v in enumerate(views(x, b)): outs[k].append(emb(v))
            if b % 9600 == 0: print(split, b, len(cr), flush=True)
        np.savez_compressed(C / f"{split}_feats.npz", f0=np.concatenate(outs[0]).astype(np.float16), fa=np.concatenate(outs[1]).astype(np.float16), fb=np.concatenate(outs[2]).astype(np.float16), rows=str(z["rows"]))
        print("saved", split, flush=True)


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g): return -ctx.lam * g, None


class Net(nn.Module):
    def __init__(self, d_in=1536, d=256):
        super().__init__(); self.g = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(0.2), nn.Linear(d, d), nn.GELU()); self.h = nn.Linear(d, 1); self.d = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
    def forward(self, x, lam=0.0):
        z = self.g(x); return self.h(z).squeeze(1), self.d(GRL.apply(z, lam)).squeeze(1), z


def train(a):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    dev = a.device; tr = np.load(C / "train_feats.npz", allow_pickle=True); te = np.load(C / "test_feats.npz", allow_pickle=True); rt = json.loads(str(tr["rows"])); re_ = json.loads(str(te["rows"]))
    y = np.array([r["label"] for r in rt], np.float32); g = np.array([r["group"] for r in rt]); hold = np.isin(g, np.random.default_rng(a.seed).choice(sorted(set(g[y == 1])), 4, replace=False))
    idx = np.arange(len(y)) if a.all else np.where(~hold)[0]
    w = np.ones(len(y), np.float32)
    for k in set(g[y == 1]): w[(g == k) & (y == 1)] = 1.0 / ((g == k) & (y == 1)).sum()
    w[y == 1] *= (y[idx] == 0).sum() / w[idx][y[idx] == 1].sum() * 0.25; w /= w[idx].mean()
    T = lambda k, s: torch.from_numpy(np.asarray(k[s], np.float32)).to(dev)
    X0, XA, XB = T(tr, "f0"), T(tr, "fa"), T(tr, "fb"); E0, EA, EB = T(te, "f0"), T(te, "fa"), T(te, "fb"); Y = torch.from_numpy(y).to(dev); Wt = torch.from_numpy(w).to(dev)
    torch.manual_seed(a.seed); net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3); rng = np.random.default_rng(a.seed); it_idx = torch.from_numpy(idx).to(dev)
    for st in range(a.steps):
        p = st / a.steps; lam = a.lam_dom * (2 / (1 + np.exp(-10 * p)) - 1)
        bi = it_idx[torch.from_numpy(rng.integers(len(idx), size=a.bs)).to(dev)]; ei = torch.from_numpy(rng.integers(len(E0), size=a.bs)).to(dev)
        xs = torch.where(torch.rand(a.bs, 1, device=dev) < 0.5, XA[bi], XB[bi]); ls, ds, _ = net(xs, lam)
        la, da, _ = net(EA[ei], lam); lb, _, _ = net(EB[ei], 0.0)
        loss_h = (F.binary_cross_entropy_with_logits(ls, Y[bi], reduction="none") * Wt[bi]).mean()
        loss_d = F.binary_cross_entropy_with_logits(torch.cat([ds, da]), torch.cat([torch.zeros_like(ds), torch.ones_like(da)]))
        pa, pb = torch.sigmoid(la), torch.sigmoid(lb); loss_c = F.mse_loss(pa, pb); ent = -(pa * torch.log(pa + 1e-6) + (1 - pa) * torch.log(1 - pa + 1e-6)).mean()
        loss = loss_h + loss_d + a.lam_cons * loss_c + a.lam_ent * ent; opt.zero_grad(); loss.backward(); opt.step()
        if (st + 1) % 500 == 0: print(f"step {st + 1}: hot {loss_h.item():.3f} dom {loss_d.item():.3f} cons {loss_c.item():.4f} ent {ent.item():.3f} (lam_dom {lam:.2f})", flush=True)
    net.eval()
    with torch.no_grad():
        sh = torch.sigmoid(net(X0)[0]).cpu().numpy(); se = torch.sigmoid(net(E0)[0]).cpu().numpy(); zt = net(X0)[2].cpu().numpy(); ze = net(E0)[2].cpu().numpy()
    if not a.all: print(f"held-out train sites (hotspots {int(y[hold].sum())}): AUROC {roc_auc_score(y[hold], sh[hold]):.3f}")
    dom = np.array([r["domain"] for r in re_]); r2 = np.random.default_rng(0); ti = r2.choice(len(zt), 4000, replace=False)
    for d in ("grey", "false-colour"):
        di = r2.choice(np.where(dom == d)[0], 3000, replace=False); Xd = np.concatenate([zt[ti], ze[di]]); yd = np.r_[np.zeros(len(ti)), np.ones(len(di))]; grp = np.r_[[rt[i]["img"] for i in ti], [re_[i]["key"] for i in di]]
        pd = cross_val_predict(LogisticRegression(max_iter=2000, C=0.5), Xd, yd, cv=GroupKFold(5), groups=grp, method="predict_proba")[:, 1]; print(f"adapted-feature domain AUC train vs test {d}: {roc_auc_score(yd, pd):.3f}")
    print(f"test p>=0.5: {(se >= 0.5).sum()} (false-colour {((se >= 0.5) & (dom == 'false-colour')).sum()}, grey {((se >= 0.5) & (dom == 'grey')).sum()})")
    np.savez_compressed(f"outputs/predictions/panel_cls_{a.name}.npz", p=se, rows=json.dumps(re_))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["feats", "train"]); ap.add_argument("--name", default="uda1"); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=512); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--lam-dom", type=float, default=0.3)
    ap.add_argument("--lam-cons", type=float, default=1.0); ap.add_argument("--lam-ent", type=float, default=0.0); ap.add_argument("--all", action="store_true", help="train on every train site (no held-out monitoring)"); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
    feats(a) if a.mode == "feats" else train(a)


if __name__ == "__main__":
    main()
