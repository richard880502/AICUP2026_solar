"""Panel classifier under the brightness-stretch / JPEG shift: does it collapse like YOLO, and does domain randomisation fix it?

Variants of every IR image before the rectified panel crops are taken (GT quads, strict dense-scene split: fold 1 = held-out group 35):
  orig           the grey image                                          (train)
  rt_rand        grey -> random p1-p99 stretch (50%) -> INFERNO -> JPEG q80-95 -> inverse LUT      (train augmentation)
  colour_rand    same colouring + JPEG, kept as a COLOUR image                                       (train augmentation)
  rt_stress      grey -> p1-p99 stretch -> INFERNO -> JPEG q90 -> inverse LUT                        (held-out stress)
  colour_stress  same, kept as colour                                                               (held-out stress)
Features = DINOv3-B mean+max patch tokens of the 224x224 crop; then logistic regression: trained on orig only vs orig+rt_rand+colour_rand,
scored on held-out group 35 under orig / rt_stress / colour_stress: AUC, AP and per-image top-1 (hotspot panel ranked first among the image's panels).

    python scripts/pipeline/panel_roi_variants.py --device 1
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "scripts/analysis")
from dino_seg import Dino  # noqa: E402
from panel_roi import MEAN, SIDE, STD, MARGIN, quad_of, rectify, to_channels  # noqa: E402
from roundtrip_stress import roundtrip  # noqa: E402

from pvdefect.datasets.labelme import load_train  # noqa: E402


def colour_crop(col, q):
    c = q.mean(0); q = c + (q - c) * (1 + 2 * MARGIN)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2; h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    k = SIDE / max(w, h, 1e-3); tw, th = max(int(round(w * k)), 4), max(int(round(h * k)), 4); ox, oy = (SIDE - tw) // 2, (SIDE - th) // 2
    dst = np.array([[ox, oy], [ox + tw, oy], [ox + tw, oy + th], [ox, oy + th]], np.float32)
    return cv2.warpPerspective(col, cv2.getPerspectiveTransform(q, dst), (SIDE, SIDE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32) / 255


@torch.no_grad()
def embed(enc, chans, dev):
    x = torch.from_numpy(((np.stack(chans) - MEAN) / STD).astype(np.float32)).permute(0, 3, 1, 2).to(dev); f = enc(x)
    return torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1).cpu().numpy().astype(np.float32)


def make_image(gray, variant, rng):
    if variant == "orig": return gray, None
    if variant == "rt_stress": return cv2.cvtColor(roundtrip(gray, True, 90), cv2.COLOR_BGR2GRAY), None
    if variant == "colour_stress": return None, roundtrip(gray, True, 90, inverse=False)
    stretch, jpeg = bool(rng.random() < 0.5), int(rng.integers(80, 96))
    if variant == "rt_rand": return cv2.cvtColor(roundtrip(gray, stretch, jpeg), cv2.COLOR_BGR2GRAY), None
    return None, roundtrip(gray, stretch, jpeg, inverse=False)  # colour_rand


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="1"); ap.add_argument("--splits", default="data/processed/splits_dense35.json"); ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    a = ap.parse_args(); dev = f"cuda:{a.device}"; enc = Dino("/tmp2/richard/models/dinov3/dinov3-vitb16-pretrain-lvd1689m", dev)
    sp = json.loads(Path(a.splits).read_text()); fold_of = dict(zip(sp["ids"], sp["fold"])); items = load_train(a.train_root, "IR"); variants = ["orig", "rt_rand", "colour_rand", "rt_stress", "colour_stress"]
    F = {v: [] for v in variants}; Y, FOLD, IMG = [], [], []
    for v in variants:
        rng = np.random.default_rng(0); buf = []
        for s in items:
            g = cv2.imread(str(s.image_path), 0); gi, ci = make_image(g, v, rng)
            for sh in s.shapes:
                if sh.label not in ("solar_panel", "hotspot") or cv2.contourArea(np.asarray(sh.points, np.float32)) < 20: continue
                q = quad_of(sh.points)
                if ci is None: crop, valid = rectify(gi.astype(np.float32) / 255, q); buf.append(to_channels(crop, valid, "raw"))
                else: buf.append(colour_crop(ci, q)[:, :, ::-1])
                if v == "orig": Y.append(sh.label == "hotspot"); FOLD.append(fold_of[s.sample_id]); IMG.append(s.sample_id)
                if len(buf) >= 256: F[v].append(embed(enc, buf, dev)); buf = []
        if buf: F[v].append(embed(enc, buf, dev))
        F[v] = np.concatenate(F[v]); print(f"[{v}] {len(F[v])} crops", flush=True)
    Y, FOLD, IMG = np.array(Y), np.array(FOLD), np.array(IMG); tr, te = FOLD != 1, FOLD == 1
    def fit(vs):
        X = np.concatenate([F[v][tr] for v in vs]); y = np.concatenate([Y[tr]] * len(vs)); sc = StandardScaler().fit(X)
        return sc, LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced").fit(sc.transform(X), y)
    by = collections.defaultdict(list)
    for k, i in enumerate(IMG[te]): by[i].append(k)
    print("\n留出密集分組 35：%d 個 hotspot / %d 個面板" % (Y[te].sum(), te.sum()))
    print("%-34s %-14s %6s %6s %12s" % ("訓練資料", "測試處理", "AUC", "AP", "每張選對(第1)"))
    for name, vs in (("灰階 only", ["orig"]), ("灰階 + 往返增強 + 彩色增強", ["orig", "rt_rand", "colour_rand"]), ("彩色 only", ["colour_rand"])):
        sc, clf = fit(vs)
        for tv in ("orig", "rt_stress", "colour_stress"):
            s_ = clf.decision_function(sc.transform(F[tv][te])); yy = Y[te]; n = top1 = 0
            for i, idx in by.items():
                idx = np.array(idx)
                if yy[idx].sum() != 1: continue
                n += 1; top1 += int((s_[idx] > s_[idx][yy[idx] == 1][0]).sum()) == 0
            print("%-34s %-14s %6.3f %6.3f %8d/%d (%.0f%%)" % (name, tv, roc_auc_score(yy, s_), average_precision_score(yy, s_), top1, n, 100 * top1 / max(n, 1)), flush=True)


if __name__ == "__main__":
    main()
