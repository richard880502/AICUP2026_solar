"""Label-free rule score on TEST panels, evaluated (not trained) against the Claude judgments of the viewed pool tiles and against #29 / #25 hotspot sets.

score = max of the high-passed (panel - neighbour median - heavy low-pass) residual inside the panel; optional repetition penalty (the same blob on many panels of one image).
"""
import glob
import json
import sys

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts/analysis")
from vlm_retest import first_pass, viewed  # noqa: E402

z = np.load("data/cache/panel_cls/test_n.npz", allow_pickle=True); C = z["crops"].astype(np.float32); X = z["ctx"].astype(np.float32); rows = json.loads(str(z["rows"]))
R = C - X; LP = np.stack([r - cv2.GaussianBlur(r, (0, 0), 10) for r in R]); inner = LP[:, 6:-6, 5:-5].reshape(len(R), -1); peak = inner.max(1); top = np.sort(inner, 1)[:, -40:].mean(1)
pool = json.load(open("data/cache/vlm/pool_order.json")); J = first_pass(); v = viewed(pool); idx = np.array([pool[n]["i"] for n in v]); y = np.array([J.get(n, 0) >= 2 for n in v]).astype(int)
dom = np.array([r["domain"] for r in rows]); base = json.load(open("outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json")); s29 = json.load(open("outputs/submissions/uploaded/final_official_claude_judged_s2.json"))
key = {(r["key"], r["obj"]): i for i, r in enumerate(rows)}
h25 = np.zeros(len(rows), bool); h29 = np.zeros(len(rows), bool)
for k in base:
    if "/IR/" not in k: continue
    for j, o in enumerate(base[k]):
        i = key.get((k, j))
        if i is not None: h25[i] = o["label"] == "hotspot"; h29[i] = s29[k][j]["label"] == "hotspot"
print(f"test panels {len(rows)} | viewed pool tiles {len(v)} (judged >=2: {y.sum()}) | #25 hot {h25.sum()} | #29 hot {h29.sum()}")
for name, f in (("hp_peak", peak), ("hp_top1%", top)):
    print(f"{name:9s}: AUROC vs my judgments (viewed tiles) {roc_auc_score(y, f[idx]):.3f} | AUROC #29 vs rest (all 29304 panels) {roc_auc_score(h29, f):.3f} | AUROC #25 vs rest {roc_auc_score(h25, f):.3f}")
    for n in (746, 1700):
        sel = np.zeros(len(rows), bool); sel[np.argsort(-f)[:n]] = True
        print(f"   top-{n}: shares {int((sel & h29).sum())} with #29, {int((sel & h25).sum())} with #25 | false-colour {int((sel & (dom == 'false-colour')).sum())} grey {int((sel & (dom == 'grey')).sum())} | min score {np.sort(f)[::-1][n - 1]:.1f}")

# --- label-free consensus + rule (equal-weight rank average; no weights fitted on the judgments)
from scipy.stats import rankdata
votes = np.zeros(len(rows)); votes[[p["i"] for p in pool]] = [p["votes"] for p in pool]
vm = np.load("data/cache/vlm/votes_matrix.npy"); allv = vm.sum(1).astype(float)  # model votes for every panel (10 models)
def rk(a): return rankdata(a) / len(a)
for name, f in (("votes only", allv + 1e-3 * top), ("rule top1% only", top), ("rank-avg(votes, rule)", rk(allv) + rk(top)), ("votes * rule>thr", allv * (top > 15))):
    print(f"{name:22s}: AUROC vs my judgments {roc_auc_score(y, f[idx]):.3f} | AUROC #29 vs rest {roc_auc_score(h29, f):.3f}", end="")
    for n in (746,):
        sel = np.zeros(len(rows), bool); sel[np.argsort(-f)[:n]] = True; print(f" | top-{n}: {int((sel & h29).sum())} shared with #29 ({(sel & h29).sum() / n:.0%}), grey {int((sel & (dom == 'grey')).sum())}")
