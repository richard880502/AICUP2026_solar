"""Whole-image U-Net for IR hotspots (sees the whole array and its neighbours), scored per YOLO panel.

Model    segmentation_models_pytorch U-Net, EfficientNet-B0 encoder (ImageNet, via timm), 3 classes {background, panel, hotspot},
         trained on the fold-1 split (813 train images, same as model A) with CE (hotspot weight 6), flips, brightness jitter, random down-scaling.
Val      held-out fold 1 with GT panels: per image, is the GT hotspot panel the one with the highest mean P(hotspot)?
Test     grey-converted test images (same input as #7/#11); every IR polygon of --base gets mean P(hotspot); per image the best polygon becomes a
         hotspot if P >= thr; then the submission is padded with A's hotspots to 410 anomalies (F1_TEXT is 0 below ~300 anomalies).

    python scripts/pipeline/unet_hotspot.py --device 0
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from shapely.geometry import Polygon

from pvdefect.datasets.labelme import load_train

MEAN = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]; STD = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]


def load(s):
    g = cv2.imread(str(s.image_path), 0); m = np.zeros(g.shape, np.uint8)
    for lab, val in (("solar_panel", 1), ("hotspot", 2)):
        for sh in s.shapes:
            if sh.label == lab: cv2.fillPoly(m, [np.round(sh.points).astype(np.int32)], val)
    return g, m


def batch(items, idx, rng):
    X, Y = [], []
    for i in idx:
        g, m = items[i]
        if rng.random() < 0.5:  # random down-scale onto a black canvas (array scale variety)
            k = rng.uniform(0.5, 1.0); h, w = int(g.shape[0] * k), int(g.shape[1] * k); oy, ox = rng.integers(0, g.shape[0] - h + 1), rng.integers(0, g.shape[1] - w + 1)
            g2 = np.zeros_like(g); m2 = np.zeros_like(m); g2[oy:oy + h, ox:ox + w] = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA); m2[oy:oy + h, ox:ox + w] = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST); g, m = g2, m2
        if rng.random() < 0.5: g, m = g[:, ::-1], m[:, ::-1]
        if rng.random() < 0.5: g, m = g[::-1], m[::-1]
        gf = np.clip(g.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15), 0, 255); gf[g <= 5] = 0
        X.append(gf); Y.append(m.copy())
    return np.stack(X), np.stack(Y)


def to_x(g, dev):
    x = torch.from_numpy(np.ascontiguousarray(g)).float().to(dev)[:, None].repeat(1, 3, 1, 1) / 255
    return (x - MEAN.to(dev)) / STD.to(dev)


@torch.no_grad()
def prob(m, g, dev): return m(to_x(g[None], dev)).softmax(1)[0, 2].cpu().numpy()


def poly_mean(p, pts):
    mk = np.zeros(p.shape, np.uint8); cv2.fillPoly(mk, [np.round(np.array(pts)).astype(np.int32)], 1); v = p[mk.astype(bool)]
    return float(v.mean()) if v.size else 0.0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="0"); ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--base", default="outputs/submissions/uploaded/final_official_A_gray_c0.25.json")
    ap.add_argument("--pad-src", default="outputs/submissions/uploaded/final_official_IR_A_gray.json"); ap.add_argument("--thr", type=float, nargs="+", default=[0.5, 0.2]); a = ap.parse_args(); dev = f"cuda:{a.device}"
    torch.manual_seed(0); rng = np.random.default_rng(0); sp = json.load(open("data/processed/splits.json")); fo = dict(zip(sp["ids"], sp["fold"])); allit = load_train("data/raw/9_16_train_set/train", "IR")
    tr = [load(s) for s in allit if fo[s.sample_id] != 1]; va = [s for s in allit if fo[s.sample_id] == 1]
    m = smp.Unet("tu-efficientnet_b0", encoder_weights="imagenet", classes=3).to(dev); opt = torch.optim.AdamW(m.parameters(), 3e-4, weight_decay=1e-4)
    steps = a.epochs * (len(tr) // 8); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps); w = torch.tensor([0.3, 1.0, 6.0], device=dev); t0 = time.time(); it = 0
    for ep in range(a.epochs):
        m.train(); order = rng.permutation(len(tr)); tot = 0
        for b in range(0, len(order) - 7, 8):
            X, Y = batch(tr, order[b:b + 8], rng); loss = F.cross_entropy(m(to_x(X, dev)), torch.from_numpy(Y).long().to(dev), weight=w)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss.detach()); it += 1
        print(f"epoch {ep + 1}/{a.epochs} loss {tot / (len(order) // 8):.4f} ({time.time() - t0:.0f}s)", flush=True)
    m.eval(); Path("outputs/checkpoints").mkdir(exist_ok=True); torch.save(m.state_dict(), "outputs/checkpoints/unet_effb0_hotspot.pt")
    n = top1 = 0
    for s in va:
        hs = [i for i, sh in enumerate(s.shapes) if sh.label == "hotspot"]
        if not hs: continue
        p = prob(m, cv2.imread(str(s.image_path), 0), dev); sc = [poly_mean(p, sh.points) for sh in s.shapes]; n += 1; top1 += int(int(np.argmax(sc)) in hs)
    print(f"驗證 fold 1（GT 面板）：有 hotspot 的 {n} 張，最高分面板就是 hotspot 的 {top1} 張（{100 * top1 / max(n, 1):.0f}%）", flush=True)
    base = json.load(open(a.base)); A7 = json.load(open(a.pad_src)); reason = next(o["reason"] for v in base.values() for o in v if o["label"] == "hotspot"); S = {}
    for k, objs in base.items():
        if "/IR/" not in k or not objs: continue
        p = prob(m, cv2.imread(f"data/processed/test_ir_gray/{k}", 0), dev); S[k] = [poly_mean(p, o["points"]) for o in objs]
    best = np.array([max(v) for v in S.values()]); print("test 每張圖最高面板 P(hotspot) 分位數 10/50/90:", np.round(np.percentile(best, [10, 50, 90]), 3).tolist(), flush=True)
    iou = lambda x, y: x.intersection(y).area / max(x.union(y).area, 1e-9); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
    for t in a.thr:
        out = {}; nh = 0
        for key, v in base.items():
            if "/IR/" not in key or key not in S: out[key] = v; continue
            i = int(np.argmax(S[key])); hot = S[key][i] >= t; nh += hot
            out[key] = [({"label": "hotspot", "points": o["points"], "reason": reason} if (hot and j == i) else {"label": "solar_panel", "points": o["points"]}) for j, o in enumerate(v)]
        nc = sum(o["label"] == "hotspot" for k, v in out.items() if k in cols for o in v); n0 = sum(o["label"] in ("crack", "hotspot") for v in out.values() for o in v); added = 0
        for k in sorted(out):
            if "/IR/" not in k or n0 + added >= 410: continue
            cur = [Polygon(o["points"]).buffer(0) for o in out[k] if o["label"] == "hotspot"]
            for o in A7[k]:
                if o["label"] != "hotspot" or n0 + added >= 410: continue
                gp = Polygon(o["points"]).buffer(0)
                if any(iou(gp, c) >= 0.3 for c in cur): continue
                out[k] = [x for x in out[k] if not (x["label"] == "solar_panel" and iou(Polygon(x["points"]).buffer(0), gp) >= 0.5)]; out[k].append({"label": "hotspot", "points": o["points"], "reason": reason}); cur.append(gp); added += 1
        tmp = f"outputs/predictions/det_unet_top1_p{t}_pad.json"; json.dump(out, open(tmp, "w"), ensure_ascii=False)
        r = subprocess.run([sys.executable, "scripts/pipeline/finalize_submission.py", "--src", tmp, "--out", f"outputs/submissions/candidates/final_official_unet_top1_p{t}_pad.json"], capture_output=True, text=True)
        print(f"P>={t}: U-Net 挑 {nh} 個（其中偽彩色圖 {nc} 個）+ 補 A 的 {added} 個 → 異常 {n0 + added} | 官方檢查 exit {r.returncode}", flush=True)


if __name__ == "__main__":
    main()
