"""Deterministic, label-free hotspot selection = model consensus x hand-written local-anomaly rule.  No fitting on any test label.

  score = (number of earlier models/submissions that marked the polygon as hotspot: votes_matrix, 10 models) x [local-anomaly score > --floor]
  local-anomaly score = mean of the 40 highest pixels of (panel - neighbour median - heavy low-pass) inside the panel (normalised crops, scripts/pipeline/panel_crops.py)
Ties are broken by the rule score.  Panel geometry = #25 polygons; the N best panels become hotspots.

    python scripts/analysis/rule_candidate.py --n 746 --floor 15
"""
import argparse
import json
import subprocess
import sys

import cv2
import numpy as np

BASE = "outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, nargs="+", default=[746]); ap.add_argument("--floor", type=float, default=15.0); a = ap.parse_args()
    z = np.load("data/cache/panel_cls/test_n.npz", allow_pickle=True); rows = json.loads(str(z["rows"])); C = z["crops"].astype(np.float32); X = z["ctx"].astype(np.float32)
    R = C - X; inner = np.stack([r - cv2.GaussianBlur(r, (0, 0), 10) for r in R])[:, 6:-6, 5:-5].reshape(len(R), -1); top = np.sort(inner, 1)[:, -40:].mean(1)
    votes = np.load("data/cache/vlm/votes_matrix.npy").sum(1).astype(float); score = votes * (top > a.floor) + 1e-4 * top
    sub = json.load(open(BASE)); reason = next(o["reason"] for v in sub.values() for o in v if o["label"] == "hotspot"); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
    for n in a.n:
        chosen = {(rows[i]["key"], rows[i]["obj"]) for i in np.argsort(-score)[:n]}; scored = {(r["key"], r["obj"]) for r in rows}; out = {k: v for k, v in sub.items() if "/IR/" not in k}
        for k in (x for x in sub if "/IR/" in x): out[k] = [{"label": "hotspot", "points": o["points"], "reason": reason} if (k, j) in chosen else {"label": "solar_panel", "points": o["points"]} if (k, j) in scored else o for j, o in enumerate(sub[k])]
        src = f"outputs/predictions/det_rule_votes_f{int(a.floor)}_top{n}.json"; cand = f"outputs/submissions/candidates/final_official_rule_votes_f{int(a.floor)}_top{n}.json"; json.dump(out, open(src, "w"), ensure_ascii=False)
        rc = subprocess.run([sys.executable, "scripts/pipeline/finalize_submission.py", "--src", src, "--out", cand], capture_output=True).returncode; nc = sum(k in cols for k, _ in chosen)
        print(f"top{n}: {len(chosen)} hotspots (false-colour {nc}, grey {len(chosen) - nc}); official check exit {rc}; {cand}")


if __name__ == "__main__":
    main()
