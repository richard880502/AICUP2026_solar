"""Relabel IR panel/hotspot candidates of a detection submission using cached classifier scores
(from scripts/hotspot_thr_sweep.py), without recomputing features.

    python scripts/hotspot_emit.py --src outputs/submissions/det_nms_c05.json --thr 0.6 --out outputs/submissions/det_nms_c05_hsclf_t06.json
At most --cap IR objects per image become `hotspot` (training GT: <= 2 per image); all other IR candidates become
`solar_panel`. EO objects are copied unchanged. New hotspot objects get the source file's hotspot sentence.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--thr", type=float, required=True)
    ap.add_argument("--cap", type=int, default=2)
    ap.add_argument("--scores", default="data/cache/hotspot_test_scores.json")
    a = ap.parse_args()
    sub = json.loads(Path(a.src).read_text(encoding="utf-8")); scores = json.loads(Path(a.scores).read_text())
    reason = next(o["reason"] for v in sub.values() for o in v if o["label"] == "hotspot")
    n_hot = n_img = n_changed_to_panel = 0
    for k, p in scores.items():
        objs = sub[k]; assert len(objs) == len(p), f"{k}: scores and objects out of sync"
        top = {int(i) for i in np.argsort(-np.asarray(p))[: a.cap] if p[i] >= a.thr}
        for i, o in enumerate(objs):
            if i in top:
                o["label"] = "hotspot"; o["reason"] = reason
            else:
                n_changed_to_panel += o["label"] == "hotspot"; o["label"] = "solar_panel"; o.pop("reason", None)
        n_hot += len(top); n_img += bool(top)
    Path(a.out).write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")
    print(f"thr {a.thr}: {n_hot} hotspots in {n_img}/{len(scores)} IR images | former YOLO hotspots turned back into panels: {n_changed_to_panel}")


if __name__ == "__main__":
    main()
