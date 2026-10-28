"""Relabel the panels of a base submission (default #25) with the stage-2 classifier and keep exactly N hotspots.

Panel polygons are untouched (so the panel score cannot change); only the solar_panel / hotspot label of each IR polygon is decided by the score:
  cls      classifier probability
  combo    mean of classifier probability and the base model's hotspot confidence (0 for polygons the base model called solar_panel)
Also reports the overlap with the base hotspots and draws the fixed 10 test images (base | candidate).

    python scripts/analysis/panel_cls_candidate.py --name pc_v1 --n 1700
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
from consistency_filter import detect  # noqa: E402
from compare_models_test import DEFAULT  # noqa: E402
from visualize_test_ir import draw, header  # noqa: E402

BASE = "outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json"; BASE_CK = "IR_f1_640_transplantv6a_flipud"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--n", type=int, default=1700); ap.add_argument("--device", default="0"); a = ap.parse_args()
    z = np.load(f"outputs/predictions/panel_cls_{a.name}.npz", allow_pickle=True); p = z["p"]; rows = json.loads(str(z["rows"])); sub = json.load(open(BASE))
    reason = next(o["reason"] for v in sub.values() for o in v if o["label"] == "hotspot"); keys = sorted({r["key"] for r in rows})
    det = dict(zip(keys, detect(YOLO(f"outputs/checkpoints/{BASE_CK}/weights/best.pt"), [f"data/processed/test_ir_gray/{k}" for k in keys], 0.1, a.device)))
    yc = np.zeros(len(rows))
    for i, r in enumerate(rows):
        if r["sub_label"] != "hotspot": continue
        P = Polygon(sub[r["key"]][r["obj"]]["points"]).buffer(0); best = 0.0
        for o in det[r["key"]]:
            if o["label"] == "hotspot":
                Q = Polygon(o["points"]).buffer(0); v = P.intersection(Q).area / max(P.union(Q).area, 1e-9)
                if v >= 0.8: best = max(best, o["conf"])
        yc[i] = best if best > 0 else 0.1  # unmatched base hotspot: lowest kept confidence
    base_hot = np.array([r["sub_label"] == "hotspot" for r in rows]); dom = np.array([r["domain"] for r in rows])
    print(f"base hotspots {base_hot.sum()} | classifier p>=0.5 on base hotspots {(p[base_hot] >= 0.5).mean():.0%}, on base panels {(p[~base_hot] >= 0.5).mean():.1%}")
    out_files = {}
    for mode, s in (("cls", p), ("combo", (p + yc) / 2)):
        sel = np.zeros(len(rows), bool); sel[np.argsort(-s)[:a.n]] = True
        out = json.loads(json.dumps(sub))
        for i, r in enumerate(rows):
            o = out[r["key"]][r["obj"]]; o["label"] = "hotspot" if sel[i] else "solar_panel"
            if sel[i]: o["reason"] = reason
            else: o.pop("reason", None)
        src = f"outputs/predictions/det_panelcls_{a.name}_{mode}_top{a.n}.json"; cand = f"outputs/submissions/candidates/final_official_panelcls_{a.name}_{mode}_top{a.n}.json"; json.dump(out, open(src, "w"), ensure_ascii=False)
        rc = subprocess.run([sys.executable, "scripts/pipeline/finalize_submission.py", "--src", src, "--out", cand], capture_output=True).returncode; out_files[mode] = out
        print(f"{mode}: {sel.sum()} hotspots (false-colour {(sel & (dom == 'false-colour')).sum()}, grey {(sel & (dom == 'grey')).sum()}); shared with base {(sel & base_hot).sum()}; score threshold {np.sort(s)[::-1][a.n - 1]:.3f}; official check exit {rc}; {cand}")
    cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json"))); pick = [f"test/IR/image/test_{i}.jpg" for i in DEFAULT]; od = Path("outputs/experiments/test_ir_vis_compare"); rws = {"falsecolour": [], "grey": []}
    for k in pick:
        g = cv2.imread(f"data/processed/test_ir_gray/{k}"); cells = []
        for lab, s_ in (("#25", sub), (f"{a.name} cls", out_files["cls"]), (f"{a.name} combo", out_files["combo"])):
            objs = s_[k]; nh = sum(o["label"] == "hotspot" for o in objs); cells.append(header(draw(g, objs, [None] * nh), f"{Path(k).stem} {lab}: {nh}"))
        rws["falsecolour" if k in cols else "grey"].append(np.hstack([c if j == 0 else np.hstack([np.full((c.shape[0], 6, 3), 255, np.uint8), c]) for j, c in enumerate(cells)]))
    for nm, rr in rws.items(): cv2.imwrite(str(od / f"compare_panelcls_{a.name}_{nm}.jpg"), np.vstack([cv2.copyMakeBorder(r, 0, 8, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for r in rr]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("figures:", od / f"compare_panelcls_{a.name}_falsecolour.jpg")


if __name__ == "__main__":
    main()
