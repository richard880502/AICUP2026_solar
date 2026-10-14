"""Candidate submission with a FIXED number of hotspots: keep the N most confident hotspot polygons over the whole test IR set (panels as usual, conf >= 0.5).

The predicted count depends heavily on the checkpoint snapshot (same run: 1702 at epoch 35 vs 1094 at epoch 40), so models are only comparable at a matched count.

    python scripts/analysis/topn_candidate.py --model IR_f1_640_transplantv7p_flipud --n 1600 --device 1
"""
import argparse
import json
import subprocess
import sys

import numpy as np
from ultralytics import YOLO

sys.path.insert(0, "scripts/pipeline")
from consistency_filter import detect  # noqa: E402

BASE = "outputs/submissions/uploaded/final_official_A_gray_c0.1.json"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, help="checkpoint folder name (weights/best.pt is used)"); ap.add_argument("--n", type=int, required=True); ap.add_argument("--device", default="0"); a = ap.parse_args()
    base = json.load(open(BASE)); keys = sorted(k for k in base if "/IR/" in k); grey = [f"data/processed/test_ir_gray/{k}" for k in keys]; reason = next(o["reason"] for v in base.values() for o in v if o["label"] == "hotspot")
    det = detect(YOLO(f"outputs/checkpoints/{a.model}/weights/best.pt"), grey, 0.1, a.device)
    confs = np.sort(np.array([o["conf"] for r in det for o in r if o["label"] == "hotspot"]))[::-1]; thr = float(confs[min(a.n, len(confs)) - 1]); out = {k: v for k, v in base.items() if "/IR/" not in k}; kept = 0
    for k, objs in zip(keys, det):
        sel = [o for o in objs if (o["label"] == "hotspot" and o["conf"] >= thr) or (o["label"] != "hotspot" and o["conf"] >= 0.5)]
        out[k] = [{"label": o["label"], "points": o["points"], **({"reason": reason} if o["label"] == "hotspot" else {})} for o in sel]; kept += sum(o["label"] == "hotspot" for o in sel)
    src = f"outputs/predictions/det_{a.model}_top{a.n}.json"; cand = f"outputs/submissions/candidates/final_official_{a.model}_top{a.n}.json"; json.dump(out, open(src, "w"), ensure_ascii=False)
    rc = subprocess.run([sys.executable, "scripts/pipeline/finalize_submission.py", "--src", src, "--out", cand], capture_output=True).returncode
    print(f"{a.model}: all hotspots at conf 0.1 = {len(confs)}, kept {kept} (confidence >= {thr:.3f}); official check exit {rc}; candidate {cand}")


if __name__ == "__main__":
    main()
