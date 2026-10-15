"""Intra-rater consistency check for the Claude-judged hotspots: re-show a shuffled random sample of already-judged pool tiles under NEW numbers.

    python scripts/analysis/vlm_retest.py make --n-pos 50 --n-mid 20 --n-neg 50     # montages data/cache/vlm/montages/retest_XX.jpg + retest_map.json
    python scripts/analysis/vlm_retest.py score                                       # agreement with the first pass (retest judgments in judg_retest.json)
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, "scripts/analysis"); sys.path.insert(0, ".")
from panel_crops import image_panels, normalise  # noqa: E402
from vlm_tiles import montage, tile  # noqa: E402

OUT = Path("data/cache/vlm")


def first_pass():
    J = {}
    for f in sorted(glob.glob(str(OUT / "judg" / "*.json"))):
        for k, v in json.load(open(f)).items(): J[int(k)] = max(J.get(int(k), 0), int(v))
    return J


def viewed(pool):
    return [n for n, p in enumerate(pool) if n < 240 or p["votes"] >= 4]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["make", "score"]); ap.add_argument("--n-pos", type=int, default=50); ap.add_argument("--n-mid", type=int, default=20); ap.add_argument("--n-neg", type=int, default=50); ap.add_argument("--seed", type=int, default=11); a = ap.parse_args()
    pool = json.load(open(OUT / "pool_order.json")); J = first_pass(); rng = np.random.default_rng(a.seed)
    if a.mode == "make":
        v = viewed(pool); pos = [n for n in v if J.get(n, 0) >= 2]; mid = [n for n in v if J.get(n, 0) == 1]; neg = [n for n in v if J.get(n, 0) == 0]
        pick = list(rng.choice(pos, a.n_pos, replace=False)) + list(rng.choice(mid, a.n_mid, replace=False)) + list(rng.choice(neg, a.n_neg, replace=False)); rng.shuffle(pick)
        base = json.load(open("outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json")); tiles = []; cache = {}
        for new, n in enumerate(pick):
            p = pool[n]; k = p["key"]
            if k not in cache:
                g = normalise(cv2.imread(f"data/processed/test_ir_gray/{k}", 0)); idx = [i for i, o in enumerate(base[k]) if len(o["points"]) >= 3 and cv2.contourArea(np.asarray(o["points"], np.float32)) >= 150]; cache = {k: (g, idx, image_panels(g, [base[k][i]["points"] for i in idx]))}
            g, idx, (C, X, Q, _) = cache[k]; j = idx.index(p["obj"]); tiles.append(tile(g, Q[j].reshape(4, 2), (C[j], X[j]), new))
        json.dump({str(i): int(n) for i, n in enumerate(pick)}, open(OUT / "retest_map.json", "w"))
        for m in range(0, len(tiles), 30): cv2.imwrite(str(OUT / "montages" / f"retest_{m // 30:02d}.jpg"), montage(tiles[m:m + 30], 5), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"retest: {len(tiles)} tiles ({a.n_pos} first-pass>=2, {a.n_mid} score 1, {a.n_neg} score 0) in {(len(tiles) + 29) // 30} montages")
    else:
        mp = {int(k): v for k, v in json.load(open(OUT / "retest_map.json")).items()}; R = {}
        for f in sorted(glob.glob(str(OUT / "judg_retest" / "*.json"))): R.update({int(k): int(v) for k, v in json.load(open(f)).items()})
        first = np.array([J.get(mp[i], 0) for i in range(len(mp))]); second = np.array([R.get(i, 0) for i in range(len(mp))]); n = len(mp)
        b1, b2 = first >= 2, second >= 2; agree = (b1 == b2).mean(); po = agree; p1, p2 = b1.mean(), b2.mean(); pe = p1 * p2 + (1 - p1) * (1 - p2); kappa = (po - pe) / (1 - pe)
        print(f"{n} tiles | binary (>=2) agreement {agree:.2f} | Cohen kappa {kappa:.2f} | exact 4-level agreement {(first == second).mean():.2f}")
        for lab, m in (("first >=2 (n=%d)" % b1.sum(), b1), ("first score 1", first == 1), ("first score 0", first == 0)): print(f"  {lab:18s}: kept >=2 on retest {np.mean(b2[m]):.2f}")
        print("  confusion (rows first 0/1/2/3, cols second 0/1/2/3):\n", np.array([[((first == i) & (second == j)).sum() for j in range(4)] for i in range(4)]))
        tp = (b1 & b2).sum(); print(f"  if retest were the 'truth': first-pass precision {tp / max(b1.sum(), 1):.2f}, recall {tp / max(b2.sum(), 1):.2f} (sample is enriched for positives)")


if __name__ == "__main__":
    main()
