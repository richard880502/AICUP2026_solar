"""Turn panel-classifier scores into submissions by RE-LABELLING the polygons of a base submission (#25): the N best panels become hotspots, all
other polygons stay / become solar_panel.  Panel geometry is untouched, so any score change comes from the hotspot decision alone.

  cls     score = classifier probability
  combo   score = mean(classifier probability, YOLO hotspot confidence of the base model; 0 for polygons the base model called solar_panel)
Also renders the fixed 10 test images (base | cls | combo) to outputs/experiments/test_ir_vis_compare/compare_<name>_*.jpg.

    python scripts/analysis/panel_cls_candidates.py --name pc_v1 --n 1700
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon
from ultralytics import YOLO

sys.path.insert(0, "scripts/pipeline"); sys.path.insert(0, "scripts/analysis")
from compare_models_test import DEFAULT  # noqa: E402
from consistency_filter import detect  # noqa: E402
from visualize_test_ir import draw, header  # noqa: E402

BASE = "outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json"; BASE_CK = "IR_f1_640_transplantv6a_flipud"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--n", type=int, default=1700); ap.add_argument("--device", default="0"); a = ap.parse_args()
    z = np.load(f"outputs/predictions/panel_cls_{a.name}.npz", allow_pickle=True); p = z["p"]; rows = json.loads(str(z["rows"])); sub = json.load(open(BASE))
    keys = sorted({r["key"] for r in rows}); det = dict(zip(keys, detect(YOLO(f"outputs/checkpoints/{BASE_CK}/weights/best.pt"), [f"data/processed/test_ir_gray/{k}" for k in keys], 0.1, a.device)))
    yconf = np.zeros(len(rows)); reason = next(o["reason"] for v in sub.values() for o in v if o["label"] == "hotspot")
    for i, r in enumerate(rows):
        o = sub[r["key"]][r["obj"]]
        if o["label"] == "hotspot":
            P = Polygon(o["points"]).buffer(0); best = max(((P.intersection(Polygon(d["points"]).buffer(0)).area / max(P.union(Polygon(d["points"]).buffer(0)).area, 1e-9), d["conf"]) for d in det[r["key"]] if d["label"] == "hotspot"), default=(0, 0))
            yconf[i] = best[1] if best[0] >= 0.5 else 0.1
    dom = np.array([r["domain"] for r in rows]); base_hot = np.array([r["sub_label"] == "hotspot" for r in rows]); out_files = {}
    print(f"base #25: {base_hot.sum()} hotspots | classifier p>=0.5 {(p >= 0.5).sum()} | Spearman(p, yolo conf) on base hotspots {np.corrcoef(np.argsort(np.argsort(p[base_hot])), np.argsort(np.argsort(yconf[base_hot])))[0, 1]:.2f}")
    for tag, s in (("cls", p), ("combo", (p + yconf) / 2)):
        top = np.argsort(-s)[:a.n]; sel = np.zeros(len(rows), bool); sel[top] = True; out = {k: v for k, v in sub.items() if "/IR/" not in k}
        chosen = {(rows[i]["key"], rows[i]["obj"]) for i in top}; scored = {(r["key"], r["obj"]) for r in rows}
        for k in (x for x in sub if "/IR/" in x):  # chosen -> hotspot; scored but not chosen -> solar_panel; unscored (tiny) polygons unchanged
            out[k] = [{"label": "hotspot", "points": o["points"], "reason": reason} if (k, j) in chosen else {"label": "solar_panel", "points": o["points"]} if (k, j) in scored else o
                      for j, o in enumerate(sub[k])]
        src = f"outputs/predictions/det_{a.name}_{tag}_top{a.n}.json"; cand = f"outputs/submissions/candidates/final_official_{a.name}_{tag}_top{a.n}.json"; json.dump(out, open(src, "w"), ensure_ascii=False)
        rc = subprocess.run([sys.executable, "scripts/pipeline/finalize_submission.py", "--src", src, "--out", cand], capture_output=True).returncode; out_files[tag] = out
        print(f"{tag:5s} top{a.n}: false-colour {(sel & (dom == 'false-colour')).sum()} / grey {(sel & (dom == 'grey')).sum()} | shared with #25 {(sel & base_hot).sum()} | min score {s[top[-1]]:.3f} | official check exit {rc} | {cand}")
    cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json"))); rws = []
    for i in DEFAULT:
        k = f"test/IR/image/test_{i}.jpg"; g = cv2.imread(f"data/processed/test_ir_gray/{k}"); cells = []
        for lab, s in (("#25", sub), ("cls", out_files["cls"]), ("combo", out_files["combo"])):
            hs = [o for o in s[k] if o["label"] == "hotspot"]; cells.append(header(draw(g, s[k], [None] * len(hs)), f"test_{i} ({'false-colour' if k in cols else 'grey'}) {lab}: {len(hs)}"))
        rws.append((k in cols, np.hstack([cells[0], np.full((cells[0].shape[0], 6, 3), 255, np.uint8), cells[1], np.full((cells[0].shape[0], 6, 3), 255, np.uint8), cells[2]])))
    d = Path("outputs/experiments/test_ir_vis_compare")
    for tag, fc in (("falsecolour", True), ("grey", False)): cv2.imwrite(str(d / f"compare_{a.name}_{tag}.jpg"), np.vstack([r for f, r in rws if f == fc]), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main()
