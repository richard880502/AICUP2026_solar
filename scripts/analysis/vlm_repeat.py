"""Repetition filter for the pool: a bright blob that appears at the same place on many panels of ONE image is a systematic artefact (reflection / vignetting), not a defect.
For every pool panel: max-3rd normalised correlation of its residual (crop - neighbour median, low-passed away) with the residuals of the OTHER panels of the same image.
Writes data/cache/vlm/repeat.json {pool_index: [rep3, n_same_image]}.
"""
import json
import numpy as np
import cv2

z = np.load("data/cache/panel_cls/test_n.npz", allow_pickle=True); rows = json.loads(str(z["rows"])); C = z["crops"].astype(np.float32); X = z["ctx"].astype(np.float32)
pool = json.load(open("data/cache/vlm/pool_order.json")); R = C - X; R = R - np.stack([cv2.GaussianBlur(r, (0, 0), 12) for r in R]); R = R[:, 6:-6, 6:-6].reshape(len(R), -1); R = (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-6)
by = {}
for i, r in enumerate(rows): by.setdefault(r["key"], []).append(i)
out = {}
for n, p in enumerate(pool):
    ids = [i for i in by[p["key"]] if i != p["i"]]
    if len(ids) < 3: out[n] = [0.0, len(ids)]; continue
    cc = (R[ids] @ R[p["i"]]) / R.shape[1]; out[n] = [float(np.sort(cc)[-3]), len(ids)]
json.dump(out, open("data/cache/vlm/repeat.json", "w"))
v = np.array([out[n][0] for n in range(len(pool))]); print("pool", len(pool), "| rep3 percentiles 10/50/90:", np.percentile(v, [10, 50, 90]).round(2), "| share >0.5:", (v > 0.5).mean().round(2), ">0.35:", (v > 0.35).mean().round(2))
J = {}
import glob
for f in sorted(glob.glob("data/cache/vlm/judg/*.json")): J.update({int(k): int(s) for k, s in json.load(open(f)).items()})
for thr in (2, 3):
    s = [n for n, sc in J.items() if sc == thr]; print(f"my score {thr}: n={len(s)}, rep3 median {np.median([out[n][0] for n in s]):.2f}, share with rep3>0.35: {np.mean([out[n][0] > 0.35 for n in s]):.2f}")
print("unscored tiles in judged montages (score 0): rep3 median", round(float(np.median([out[n][0] for n in range(240) if n not in J])), 2))
