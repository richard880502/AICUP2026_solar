"""Label-free proxy evaluation of a per-panel score on TEST (evaluation only, nothing here is trained on test labels):
  - share of panels flagged in each domain at the top-N cut (false-colour vs grey)
  - overlap of the top-N with the #29 hotspot set and with #25
  - AUROC of the score against the Claude judgments of the viewed pool tiles (reference noise: the retest agreement is 0.82)

    python scripts/analysis/proxy_eval.py --scores pc_v1 pc_v2 pc_v3   (reads outputs/predictions/panel_cls_<name>.npz)   or   --rule
"""
import argparse
import json
import sys

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "scripts/analysis")
from vlm_retest import first_pass, viewed  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--scores", nargs="*", default=[]); ap.add_argument("--rule", action="store_true"); ap.add_argument("--n", type=int, default=746); a = ap.parse_args()
z = np.load("data/cache/panel_cls/test_n.npz", allow_pickle=True); rows = json.loads(str(z["rows"])); dom = np.array([r["domain"] for r in rows]); key = {(r["key"], r["obj"]): i for i, r in enumerate(rows)}
pool = json.load(open("data/cache/vlm/pool_order.json")); J = first_pass(); v = viewed(pool); idx = np.array([pool[n]["i"] for n in v]); y = np.array([J.get(n, 0) >= 2 for n in v]).astype(int)
def hotset(path):
    d = json.load(open(path)); h = np.zeros(len(rows), bool)
    for k, vv in d.items():
        if "/IR/" in k:
            for j, o in enumerate(vv):
                i = key.get((k, j))
                if i is not None: h[i] = o["label"] == "hotspot"
    return h
h29 = hotset("outputs/submissions/uploaded/final_official_claude_judged_s2.json"); h25 = hotset("outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json")
scores = {}
for nme in a.scores: scores[nme] = np.load(f"outputs/predictions/panel_cls_{nme}.npz", allow_pickle=True)["p"]
if a.rule:
    C = z["crops"].astype(np.float32); X = z["ctx"].astype(np.float32); R = C - X; top = np.sort(np.stack([r - cv2.GaussianBlur(r, (0, 0), 10) for r in R])[:, 6:-6, 5:-5].reshape(len(R), -1), 1)[:, -40:].mean(1)
    votes = np.load("data/cache/vlm/votes_matrix.npy").sum(1).astype(float); scores["rule top1%"] = top; scores["votes x rule>15 (uses 10 models)"] = votes * (top > 15) + 1e-4 * top
print(f"{'score':34s} | AUROC vs my judgments | top-{a.n}: shared w/ #29 | w/ #25 | grey share | (#29 has grey share {(h29 & (dom == 'grey')).sum() / h29.sum():.0%})")
for nme, s in scores.items():
    sel = np.zeros(len(rows), bool); sel[np.argsort(-s)[:a.n]] = True
    print(f"{nme:34s} | {roc_auc_score(y, s[idx]):.3f} | {int((sel & h29).sum()):4d} ({(sel & h29).sum() / a.n:.0%}) | {int((sel & h25).sum()):4d} | {(sel & (dom == 'grey')).sum() / a.n:.0%}")
