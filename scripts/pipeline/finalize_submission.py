"""Rewrite a submission so it matches the organiser's format exactly, then validate it with their own CLI.

 * the skeleton comes from `make_submission.py --template` (official key order and one-key-per-line layout)
 * every object carries only `label` and `points`, plus `reason` for crack/hotspot (never for solar_panel)
 * validated with `make_submission.py --check` (the organisers' own validator)

    python scripts/pipeline/finalize_submission.py --src outputs/submissions/uploaded/full_f1_conf0.5_qwen_rag.json \
        --out outputs/submissions/final_official_qwen_rag.json
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ANOMALY = ("hotspot", "crack")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--official", default="data/raw/9_16_train_set/make_submission.py")
    ap.add_argument("--test-images", default="data/processed/test_images.csv")
    ap.add_argument("--fixed-json", default="data/processed/reason_baseline.json")
    a = ap.parse_args()
    official, csv_path = str(Path(a.official).resolve()), str(Path(a.test_images).resolve())

    with tempfile.TemporaryDirectory() as td:  # official template -> official key order
        tpl = str(Path(td) / "template.json")
        subprocess.run([sys.executable, official, "--template", tpl, "--test-images", csv_path], check=True, capture_output=True)
        keys = list(json.loads(Path(tpl).read_text(encoding="utf-8")))

    src = json.loads(Path(a.src).read_text(encoding="utf-8"))
    fixed = json.loads(Path(a.fixed_json).read_text(encoding="utf-8"))
    missing = set(src) - set(keys)
    if missing:
        raise SystemExit(f"{len(missing)} source keys are not in the official key list, e.g. {sorted(missing)[:3]}")

    lines, n_obj, n_fallback = [], 0, 0
    for k in keys:
        objs = []
        for o in src.get(k, []):
            c = {"label": o["label"], "points": [[float(x), float(y)] for x, y in o["points"]]}
            if o["label"] in ANOMALY:
                text = (o.get("reason") or o.get("root_cause") or "").strip()
                if not text:
                    text, n_fallback = fixed[o["label"]], n_fallback + 1
                c["reason"] = text
            objs.append(c)
        n_obj += len(objs)
        lines.append(f"  {json.dumps(k, ensure_ascii=False)}: {json.dumps(objs, ensure_ascii=False)}")
    Path(a.out).write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")
    print(f"wrote {a.out}: {len(keys)} keys, {n_obj} objects, {n_fallback} empty reasons replaced by the fixed sentence")

    r = subprocess.run([sys.executable, official, "--check", a.out, "--test-images", csv_path], capture_output=True, text=True)
    print("--- official `make_submission.py --check` (exit code %d):" % r.returncode)
    print(r.stdout + r.stderr)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
