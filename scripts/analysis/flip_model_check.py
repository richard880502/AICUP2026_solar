"""Label-free test-side check of IR models trained to break the bottom-row position shortcut, and their submission candidates.

For each model (A for reference): predict the grey-converted test IR at panel conf 0.5 / hotspot conf 0.1 (same pipeline as #19), then report
  hotspots        total, false-colour / grey split, images with >= 1 hotspot, mean per image with >= 1
  bottom bias     vertical position of hotspots inside dense scenes (0 = top row, 1 = bottom row); train GT is 0.97-1.00
  flip retention  share of hotspots still predicted when the image is flipped upside down (A: 28%); position-free models should be higher
Candidates replace only the IR part of #19 (EO, crack, text unchanged) and are validated with the official checker.

    python scripts/analysis/flip_model_check.py --models IR_f1_640_scale065_flipud IR_f1_640_scale065_flipud_tr025
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon
from ultralytics import YOLO

sys.path.insert(0, "scripts/pipeline")
from consistency_filter import detect  # noqa: E402

BASE = "outputs/submissions/uploaded/final_official_A_gray_c0.1.json"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--device", default="0"); ap.add_argument("--conf", type=float, default=0.1, help="hotspot confidence floor (file names carry it: _c0.1 is the default)"); a = ap.parse_args(); ctag = f"c{a.conf:g}"
    base = json.load(open(BASE)); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
    keys = sorted(k for k in base if "/IR/" in k); grey = [f"data/processed/test_ir_gray/{k}" for k in keys]
    tmp = Path("data/cache/flip_check"); tmp.mkdir(parents=True, exist_ok=True); flipped = []; H = {}
    for k, g in zip(keys, grey):
        im = cv2.imread(g); H[k] = im.shape[0]; p = tmp / (Path(k).stem + ".png"); cv2.imwrite(str(p), im[::-1]); flipped.append(str(p))
    reason = next(o["reason"] for v in base.values() for o in v if o["label"] == "hotspot")
    iou = lambda x, y: x.intersection(y).area / max(x.union(y).area, 1e-9); res = {}
    for name in ["IR_f1_640_scale065"] + a.models:
        m = YOLO(f"outputs/checkpoints/{name}/weights/best.pt")
        det = dict(zip(keys, detect(m, grey, a.conf, a.device))); fdet = dict(zip(keys, detect(m, flipped, a.conf, a.device)))
        out = {k: v for k, v in base.items() if "/IR/" not in k}; ys = []; kept = tot = 0
        for k in keys:
            objs = [o for o in det[k] if o["label"] == "hotspot" or o["conf"] >= 0.5]
            out[k] = [{"label": o["label"], "points": o["points"], **({"reason": reason} if o["label"] == "hotspot" else {})} for o in objs]
            hs = [Polygon(o["points"]).buffer(0) for o in objs if o["label"] == "hotspot"]
            fh = [Polygon([(x, H[k] - 1 - y) for x, y in o["points"]]).buffer(0) for o in fdet[k] if o["label"] == "hotspot"]
            tot += len(hs); kept += sum(any(iou(P, Q) >= 0.5 for Q in fh) for P in hs)
            if len(objs) >= 60:
                cy = [np.mean(np.asarray(o["points"])[:, 1]) for o in objs]; lo, hi = min(cy), max(cy)
                ys += [(np.mean(np.asarray(o["points"])[:, 1]) - lo) / max(hi - lo, 1) for o in objs if o["label"] == "hotspot"]
        n = {k: sum(o["label"] == "hotspot" for o in out[k]) for k in keys}; nc = sum(n[k] for k in keys if k in cols); imgs = sum(v > 0 for v in n.values())
        r = {"hotspots": tot, "false_colour": nc, "grey": tot - nc, "images_with_hotspot": imgs, "per_positive_image": round(tot / max(imgs, 1), 2),
             "dense_vertical_p25_50_75": np.percentile(ys, [25, 50, 75]).round(2).tolist() if ys else None, "flip_retention": round(kept / max(tot, 1), 3)}
        if name != "IR_f1_640_scale065":
            src = f"outputs/predictions/det_{name}_{ctag}.json"; json.dump(out, open(src, "w"), ensure_ascii=False); cand = f"outputs/submissions/candidates/final_official_{name}_{ctag}.json"
            r["official_check_exit"] = subprocess.run([sys.executable, "scripts/pipeline/finalize_submission.py", "--src", src, "--out", cand], capture_output=True).returncode; r["candidate"] = cand
        res[name] = r; print(name, json.dumps(r, ensure_ascii=False), flush=True)
    shutil.rmtree(tmp); json.dump(res, open("outputs/experiments/flip_model_check.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
