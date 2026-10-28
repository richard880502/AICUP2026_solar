"""Test-set hotspot count of every saved epoch of one run (hotspot conf 0.1, same pipeline as the submissions), split by domain.

    python scripts/analysis/epoch_count_scan.py --run IR_f1_640_transplantv9geo_flipud --epochs 20 39 --device 0
"""
import argparse
import json
import sys

from ultralytics import YOLO

sys.path.insert(0, "scripts/pipeline")
from consistency_filter import detect  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--epochs", type=int, nargs=2, default=[20, 39]); ap.add_argument("--device", default="0"); a = ap.parse_args()
    base = json.load(open("outputs/submissions/uploaded/final_official_A_gray_c0.1.json")); keys = sorted(k for k in base if "/IR/" in k); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json")))
    grey = [f"data/processed/test_ir_gray/{k}" for k in keys]; W = f"outputs/checkpoints/{a.run}/weights"
    for e in list(range(a.epochs[0], a.epochs[1] + 1)) + ["last"]:
        det = detect(YOLO(f"{W}/epoch{e}.pt" if e != "last" else f"{W}/last.pt"), grey, 0.1, a.device)
        h = [(k in cols) for k, r in zip(keys, det) for o in r if o["label"] == "hotspot"]
        print(f"epoch {e}: hotspots {len(h)} (false-colour {sum(h)}, grey {len(h) - sum(h)})", flush=True)


if __name__ == "__main__":
    main()
