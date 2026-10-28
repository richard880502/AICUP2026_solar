"""AdaBN: align a trained YOLO model to the TEST feature space without labels and without training the weights.

Every BatchNorm layer's running mean / variance is reset and re-estimated on unlabeled test images (letterboxed exactly like inference), SEPARATELY for the false-colour (converted) and the native
grey test images -> two checkpoints.  Each domain is then predicted with its own checkpoint and the two halves are merged into one submission (panels conf >= 0.5, hotspots conf >= --conf).
Weights are untouched; only normalisation statistics change.  No test labels are used.

    python scripts/analysis/adabn.py --model IR_f1_640_transplantv6a_flipud --device cuda:0
"""
import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, "scripts/pipeline")
from consistency_filter import detect  # noqa: E402

BASE = "outputs/submissions/uploaded/final_official_A_gray_c0.1.json"


def letterbox(img, size=640):
    h, w = img.shape[:2]; r = min(size / h, size / w); nh, nw = round(h * r), round(w * r); out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2; out[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR); return out


@torch.no_grad()
def adapt(ckpt_path, paths, device, out_dir, bs=16):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False); net = copy.deepcopy(ck["model"]).float().to(device); net.eval(); n_bn = 0
    for m in net.modules():
        if isinstance(m, torch.nn.BatchNorm2d): m.reset_running_stats(); m.momentum = None; m.train(); n_bn += 1  # cumulative average over all batches
    for b in range(0, len(paths), bs):
        x = np.stack([letterbox(cv2.imread(p))[:, :, ::-1] for p in paths[b:b + bs]]); x = torch.from_numpy(x.copy()).permute(0, 3, 1, 2).float().div(255).to(device); net(x)
    net.eval(); ck2 = dict(ck); ck2["model"] = net.half().cpu(); ck2.pop("ema", None); ck2["optimizer"] = None
    out_dir.mkdir(parents=True, exist_ok=True); torch.save(ck2, out_dir / "best.pt"); return n_bn


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--weights", default="best"); ap.add_argument("--conf", type=float, default=0.1); ap.add_argument("--device", default="cuda:0"); a = ap.parse_args()
    base = json.load(open(BASE)); keys = sorted(k for k in base if "/IR/" in k); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json"))); reason = next(o["reason"] for v in base.values() for o in v if o["label"] == "hotspot")
    src_ck = f"outputs/checkpoints/{a.model}/weights/{a.weights}.pt"; out = {k: v for k, v in base.items() if "/IR/" not in k}; dev_idx = a.device.split(":")[-1]; counts = {}
    from ultralytics import YOLO
    for dom, sel in (("fc", [k for k in keys if k in cols]), ("grey", [k for k in keys if k not in cols])):
        paths = [f"data/processed/test_ir_gray/{k}" for k in sel]; d = Path(f"outputs/checkpoints/{a.model}_adabn_{dom}/weights"); n_bn = adapt(src_ck, paths, a.device, d)
        det = detect(YOLO(str(d / "best.pt")), paths, a.conf, dev_idx); counts[dom] = 0
        for k, objs in zip(sel, det):
            keep = [o for o in objs if o["label"] == "hotspot" or o["conf"] >= 0.5]; counts[dom] += sum(o["label"] == "hotspot" for o in keep)
            out[k] = [{"label": o["label"], "points": o["points"], **({"reason": reason} if o["label"] == "hotspot" else {})} for o in keep]
        print(f"{dom}: {len(sel)} images, {n_bn} BatchNorm layers re-estimated, hotspots {counts[dom]}", flush=True)
    name = f"{a.model}_adabn_c{a.conf:g}"; srcp = f"outputs/predictions/det_{name}.json"; cand = f"outputs/submissions/candidates/final_official_{name}.json"; json.dump(out, open(srcp, "w"), ensure_ascii=False)
    rc = subprocess.run([sys.executable, "scripts/pipeline/finalize_submission.py", "--src", srcp, "--out", cand], capture_output=True).returncode
    print(f"total hotspots {sum(counts.values())} (false-colour {counts['fc']}, grey {counts['grey']}); official check exit {rc}; {cand}")


if __name__ == "__main__":
    main()
