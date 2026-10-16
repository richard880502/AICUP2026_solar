"""#29 judgments + the blind-spot judgments (panels with 0-1 model votes and rule score > 30; vlm_tiles.py pool --pool-file pool2.json --prefix r2).

Final hotspots = (#29 set) U (blind-spot panels with my score >= --min-score).  Reports the numbers and writes the candidate file(s).
    python scripts/analysis/vlm_assemble2.py --min-score 2
"""
import argparse
import glob
import json
import subprocess
import sys

BASE = "outputs/submissions/uploaded/final_official_IR_f1_640_transplantv6a_flipud_c0.1.json"; S29 = "outputs/submissions/uploaded/final_official_claude_judged_s2.json"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--min-score", type=int, nargs="+", default=[2, 3]); a = ap.parse_args()
    order = json.load(open("data/cache/vlm/r2_order.json")); J = {}
    for f in sorted(glob.glob("data/cache/vlm/judg_r2/*.json")):
        mont = int(f.split("/")[-1][:-5])
        for k, v in json.load(open(f)).items(): J[int(k)] = int(v)
    s29 = json.load(open(S29)); base = json.load(open(BASE)); cols = set(json.load(open("outputs/experiments/test_IR_false_colour_images.json"))); reason = next(o["reason"] for v in base.values() for o in v if o["label"] == "hotspot")
    print(f"blind-spot pool {len(order)} tiles; scored>0: {len(J)}; score counts " + str({s: sum(1 for v in J.values() if v == s) for s in (1, 2, 3)}))
    for ms in a.min_score:
        add = {(order[n]["key"], order[n]["obj"]) for n, v in J.items() if v >= ms}; out = {k: [dict(o) for o in v] for k, v in s29.items()}
        for k, j in add:
            o = out[k][j]; o.update({"label": "hotspot", "reason": reason})
        nh = sum(o["label"] == "hotspot" for k in out if "/IR/" in k for o in out[k]); nc = sum(o["label"] == "hotspot" for k in out if k in cols for o in out[k])
        src = f"outputs/predictions/det_claude_judged_plus_s{ms}.json"; cand = f"outputs/submissions/candidates/final_official_claude_judged_plus_blind_s{ms}.json"; json.dump(out, open(src, "w"), ensure_ascii=False)
        rc = subprocess.run([sys.executable, "scripts/pipeline/finalize_submission.py", "--src", src, "--out", cand], capture_output=True).returncode
        print(f"  blind score>={ms}: +{len(add)} panels (false-colour {sum(k in cols for k, _ in add)}, grey {sum(k not in cols for k, _ in add)}) -> {nh} hotspots total (false-colour {nc}, grey {nh - nc}); official check exit {rc}; {cand}")


if __name__ == "__main__":
    main()
