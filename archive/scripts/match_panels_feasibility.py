"""Can EO panels be matched to IR panels from their LAYOUT alone? (instance-level multimodal fusion feasibility)

For pairs with exactly one EO crack and one panel-sized IR hotspot (assumed to be the same physical panel: a weak ground truth),
find the similarity transform (scale, translation; no rotation) that best maps the EO panel centres onto the IR panel centres by
hypothesising every (EO panel, IR panel) pair, then map the EO crack centre into the IR image.
Success = the IR panel nearest to the mapped point is the hotspot panel. Reported against a random-guess baseline (mean 1/N_ir).
Uses GT polygons for BOTH modalities (an upper bound on what predicted polygons would give).

    python scripts/match_panels_feasibility.py
"""
import argparse

import numpy as np
from shapely.geometry import Polygon

from pvdefect.datasets.labelme import load_train


def centres_sizes(shapes):
    P = [Polygon(sh.points) for sh in shapes]
    return np.array([p.centroid.coords[0] for p in P]), np.array([np.sqrt(p.area) for p in P])


def best_transform(ce, se, ci, si, scales):
    """Return (scale, t, inliers, runner_up_inliers) maximising matched EO centres."""
    tol_ir = 0.4 * np.median(si)
    best = (None, None, -1, -1)
    for s in scales:
        cs = ce * s
        cand = (ci[None, :, :] - cs[:, None, :]).reshape(-1, 2)  # translation hypotheses from every (EO i, IR j)
        for t in cand[:: max(1, len(cand) // 400)] if len(cand) > 400 else cand:
            d = np.linalg.norm((cs + t)[:, None, :] - ci[None, :, :], axis=2).min(1)
            inl = int((d < tol_ir).sum())
            if inl > best[2]:
                best = (s, t, inl, best[2])
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", default="data/raw/9_16_train_set/train")
    a = ap.parse_args()
    eo = {s.sample_id: s for s in load_train(a.train_root, "EO")}; ir = {s.sample_id: s for s in load_train(a.train_root, "IR")}
    ok, n, rnd, conf_ok, conf_n = 0, 0, [], 0, 0
    for i in eo:
        ec = [k for k, sh in enumerate(eo[i].shapes) if sh.label == "crack"]; ih = [k for k, sh in enumerate(ir[i].shapes) if sh.label == "hotspot"]
        if len(ec) != 1 or len(ih) != 1: continue
        ce, se = centres_sizes(eo[i].shapes); ci, si = centres_sizes(ir[i].shapes)
        if Polygon(ir[i].shapes[ih[0]].points).area < 0.5 * np.median(si ** 2): continue  # small local hotspot
        ratio = np.median(si) / np.median(se)
        scales = ratio * np.exp(np.linspace(-0.9, 0.9, 25))  # +-2.5x around the size-ratio guess
        s, t, inl, _ = best_transform(ce, se, ci, si, scales)
        mapped = ce[ec[0]] * s + t; j = int(np.argmin(np.linalg.norm(ci - mapped, axis=1)))
        hit = j == ih[0]; ok += hit; n += 1; rnd.append(1 / len(ci))
        strong = inl >= max(4, 0.6 * min(len(ce), len(ci))); conf_n += strong; conf_ok += hit and strong
    print(f"pairs evaluated: {n} | correct crack->hotspot panel match: {ok}/{n} = {ok/n:.0%} | random-guess baseline {np.mean(rnd):.0%}")
    print(f"among pairs with a confident layout alignment (inliers >= 60% of the smaller panel set): {conf_ok}/{conf_n} correct" + (f" = {conf_ok/conf_n:.0%}" if conf_n else ""))


if __name__ == "__main__":
    main()
