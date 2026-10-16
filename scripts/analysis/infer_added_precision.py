"""From two leaderboard hotspot scores and their prediction counts, infer the precision of the panels that differ (F1 = 2TP/(P+G), G = unknown number of true hotspots).

    python scripts/analysis/infer_added_precision.py --base-score 0.42953 --base-n 746 --new-score 0.45 --new-n 831
Assumes the new set = the base set plus (new-n - base-n) extra panels (true for the blind-spot candidates).  IoU < 1 makes the real TP slightly smaller, so read the output as an upper bound.
"""
import argparse

ap = argparse.ArgumentParser(); ap.add_argument("--base-score", type=float, required=True); ap.add_argument("--base-n", type=int, required=True); ap.add_argument("--new-score", type=float, required=True); ap.add_argument("--new-n", type=int, required=True)
ap.add_argument("--G", type=int, nargs="+", default=[500, 600, 800, 1000, 1500]); a = ap.parse_args(); extra = a.new_n - a.base_n
print(f"base {a.base_score:.4f} @ {a.base_n} -> new {a.new_score:.4f} @ {a.new_n}: {extra:+d} panels; break-even precision of the added panels = F1/2 ~ {a.base_score / 2:.0%}")
for G in a.G:
    tp0 = a.base_score * (a.base_n + G) / 2; tp1 = a.new_score * (a.new_n + G) / 2; add = tp1 - tp0
    print(f"  G={G:4d}: base TP {tp0:5.0f} (precision {tp0 / a.base_n:.0%}, recall {tp0 / G:.0%}) | new TP {tp1:5.0f} | added TP {add:6.1f} of {extra} -> precision of added panels {add / extra:.0%}")
