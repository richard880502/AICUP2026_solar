"""Label-level EDA for the training set (plan §26). Writes a markdown report.

    python scripts/analysis/eda.py --train-root data/raw/9_16_train_set/train --out data/processed/eda.md

Image-content checks (EO/IR alignment, near-duplicates, test-vs-train similarity) are
separate because they decode images; see scripts/pipeline/make_splits.py and align_rgb_thermal.py.
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from pvdefect.datasets.labelme import DEFECT_OF, MODALITIES, load_train


def poly(points):
    p = Polygon(points)
    return p if p.is_valid else p.buffer(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    ap.add_argument("--out", default="data/processed/eda.md")
    a = ap.parse_args()

    data = {m: load_train(a.train_root, m) for m in MODALITIES}
    L = ["# EDA (labels)\n"]
    pair_ok = [s.sample_id for s in data["EO"]] == [s.sample_id for s in data["IR"]]
    L.append(f"- pairs: {len(data['EO'])}, EO/IR ids identical: {pair_ok}")

    for m, ss in data.items():
        defect = DEFECT_OF[m]
        cls = Counter(sh.label for s in ss for sh in s.shapes)
        img_with = {c: sum(any(sh.label == c for sh in s.shapes) for s in ss) for c in cls}
        verts = Counter((sh.label, len(sh.points)) for s in ss for sh in s.shapes)
        geo = defaultdict(list)
        d_iou, n_panels, n_defects = [], [], []
        for s in ss:
            P = [(sh.label, poly(sh.points)) for sh in s.shapes]
            pan = [p for l, p in P if l == "solar_panel"]
            n_panels.append(len(pan))
            n_defects.append(sum(l == defect for l, _ in P))
            for l, p in P:
                x0, y0, x1, y1 = p.bounds
                geo[l].append((x1 - x0, y1 - y0, p.area))
                if l == defect:
                    d_iou.append(max((p.intersection(q).area / p.union(q).area for q in pan if p.intersects(q)), default=0.0))
        reasons = Counter(sh.reason for s in ss for sh in s.shapes if sh.label == defect)

        L += [f"\n## {m}", f"- image size(s): {dict(Counter((s.width, s.height) for s in ss))}",
              f"- instances: {dict(cls)}; images containing each: {img_with}",
              f"- vertex counts: {sorted(verts.items())}",
              f"- panels/img mean {np.mean(n_panels):.1f} (min {min(n_panels)}, max {max(n_panels)}); "
              f"{defect}/img distribution {dict(Counter(n_defects))}",
              f"- {defect} polygons whose IoU with any solar_panel polygon is 0: {np.mean(np.array(d_iou) == 0):.0%} "
              f"(defect polygons replace panel polygons rather than overlap them)",
              f"- {defect} reasons: {sum(reasons.values())} total, {len(reasons)} unique, "
              f"missing: {sum(1 for s in ss for sh in s.shapes if sh.label == defect and not sh.reason)}",
              "\n| class | n | bbox w p5/50/95 | bbox h p5/50/95 | sqrt(area) <32 / 32-96 / >=96 |", "|---|---|---|---|---|"]
        for l, v in geo.items():
            v = np.array(v); r = np.sqrt(v[:, 2])
            q = lambda j: "/".join(f"{x:.0f}" for x in np.percentile(v[:, j], [5, 50, 95]))
            L.append(f"| {l} | {len(v)} | {q(0)} | {q(1)} | {np.mean(r < 32):.2f} / {np.mean((r >= 32) & (r < 96)):.2f} / {np.mean(r >= 96):.2f} |")

    co = Counter(
        (any(sh.label == "crack" for sh in e.shapes), any(sh.label == "hotspot" for sh in i.shapes))
        for e, i in zip(data["EO"], data["IR"])
    )
    pc = np.array([[sum(sh.label != DEFECT_OF[m] for sh in s.shapes) + sum(sh.label == DEFECT_OF[m] for sh in s.shapes)
                    for s in data[m]] for m in MODALITIES])
    L += ["\n## Pairing",
          f"- (EO has crack, IR has hotspot) counts: {dict(co)}",
          f"- corr(#EO panels, #IR panels) = {np.corrcoef(pc[0], pc[1])[0, 1]:.2f}; "
          f"exactly equal on {np.mean(pc[0] == pc[1]):.0%} of pairs"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
