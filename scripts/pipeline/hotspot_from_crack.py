"""Derive IR hotspots from EO crack detections via panel-layout matching and write a new detection submission.

For every scene id with >=1 EO crack: match the EO polygon layout (panels + cracks) onto the IR polygon layout (panels + hotspots), map each
EO crack into IR and relabel the nearest IR polygon as `hotspot` (at most --cap per scene). With --union the IR YOLO's own hotspots are kept too;
otherwise they are turned back into `solar_panel`. EO objects are copied unchanged.
Offline (val fold 1, predicted polygons): recall 0.82 at every IR scale, precision 0.48; IR-YOLO alone drops to recall 0.05 at x0.35.

    python scripts/pipeline/hotspot_from_crack.py --src outputs/submissions/intermediate/det_nms_c05.json --out outputs/submissions/det_nms_c05_crackmap.json --union
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from pvdefect.inference.panel_match import best_transform, centres_sizes, map_to_ir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=2)
    ap.add_argument("--union", action="store_true", help="keep the IR YOLO's own hotspots in addition to the mapped ones")
    a = ap.parse_args()
    sub = json.loads(Path(a.src).read_text(encoding="utf-8"))
    reason = next(o["reason"] for v in sub.values() for o in v if o["label"] == "hotspot")
    sid = lambda k: re.search(r"(test_\d+)", k).group(1)
    ir_key = {sid(k): k for k in sub if "/IR/" in k}
    n_scene = n_mapped = n_none = n_kept = 0; inl_frac = []; picked_all = {}
    for k, eo_objs in sub.items():
        if "/EO/" not in k: continue
        cracks = [o for o in eo_objs if o["label"] == "crack"]
        if not cracks: continue
        n_scene += 1; irk = ir_key[sid(k)]; ir_objs = sub[irk]
        if not ir_objs: n_none += len(cracks); continue
        ce, se = centres_sizes([o["points"] for o in eo_objs]); ci, si = centres_sizes([o["points"] for o in ir_objs])
        s, t, inl = best_transform(ce, se, ci, si); inl_frac.append(inl / max(min(len(ce), len(ci)), 1))
        picked = []
        for c in cracks[: a.cap]:
            j = map_to_ir(centres_sizes([c["points"]])[0][0], s, t, ci, si)
            if j is None: n_none += 1
            elif j not in picked: picked.append(j)
        picked_all[irk] = picked
    for irk, objs in ((k, v) for k, v in sub.items() if "/IR/" in k):
        keep = set(picked_all.get(irk, []))
        for i, o in enumerate(objs):
            if i in keep:
                o["label"] = "hotspot"; o["reason"] = reason; n_mapped += 1
            elif o["label"] == "hotspot":
                if a.union: n_kept += 1
                else: o["label"] = "solar_panel"; o.pop("reason", None)
    Path(a.out).write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")
    h = sum(o["label"] == "hotspot" for k, v in sub.items() if "/IR/" in k for o in v)
    print(f"scenes with EO crack: {n_scene} | crack->IR mapped hotspots: {n_mapped} | unmapped cracks: {n_none} | kept IR-YOLO hotspots (union): {n_kept} | total IR hotspots: {h}")
    print(f"layout inlier share (median over scenes): {np.median(inl_frac):.2f} [p10 {np.percentile(inl_frac,10):.2f}, p90 {np.percentile(inl_frac,90):.2f}]")


if __name__ == "__main__":
    main()
