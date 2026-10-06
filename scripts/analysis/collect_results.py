"""Experiment registry: one row per trained model, with config, training summary and scale-shifted validation metrics.

Sources
  * training runs   outputs/checkpoints/<run>/{args.yaml,results.csv}
  * scale-shift eval outputs/experiments/scaled/<run>.json (written by eval_scaled.py --out-json), else parsed from
                     outputs/experiments/raw/scaled_eval_<tag>.log (older runs)
  * leaderboard      outputs/experiments/submissions.json (scores the user reported; maintained by hand)
Writes outputs/experiments/results.csv and results.md, and prints the table with deltas vs the baseline run.

    python scripts/analysis/collect_results.py
"""
import json
import re
from pathlib import Path

import pandas as pd
import yaml

CK = Path("outputs/checkpoints"); EX = Path("outputs/experiments")
# run dir -> (short tag, raw-log tag for older evals)
RUNS = {
    "yolo11s_IR_f1_640": ("baseline 640", "baseline"),
    "IR_f1_640_scale065": ("A 640 + scale0.65", "A"),
    "IR_f1_960_scale065": ("B 960 + scale0.65", "B"),
    "IR_f1_640_scale085": ("A2 640 + scale0.85", None),
    "IR_all_640_scale065": ("A_all 640 + scale0.65 (all data)", None),
}
# scaled-eval JSONs without a YOLO training dir (DINOv3 frozen-encoder runs, strict-split controls): file stem -> (tag, encoder, split)
EXTRA = [  # (file stem, tag, encoder, split, hotspot threshold or None when the file has one)
    ("dinov3_vits16_f1", "DINOv3 ViT-S/16 frozen+head", "DINOv3-S", "fold1", None),
    ("dinov3_vitb16_frozen_head", "DINOv3 ViT-B/16 frozen+head", "DINOv3-B", "fold1", None),
    ("dinov3_vitb16_f1_panel", "DINOv3 ViT-B/16 frozen+head thr0.7", "DINOv3-B", "fold1", 0.7),
    ("dinov3_vitb16_up1", "DINOv3 ViT-B/16 input x1 thr0.7", "DINOv3-B", "fold1", 0.7),
    ("dinov3_vitb16_up3", "DINOv3 ViT-B/16 input x3 thr0.7", "DINOv3-B", "fold1", 0.7),
    ("dinov3_vitl16_f1", "DINOv3 ViT-L/16 frozen+head thr0.7", "DINOv3-L", "fold1", 0.7),
    ("dinov3_vitb16_strict0", "DINOv3 ViT-B/16 strict fold0", "DINOv3-B", "strict0", None),
    ("IR_strict0_640_scale065", "YOLO A recipe strict fold0", "YOLO11s", "strict0", None),
]
LINE = re.compile(r"scale\s+([\d.]+) \| IoU0\.5: (.*?)  \|\|  IoU0\.75: (.*)")
CLS = re.compile(r"(solar_pa|hotspot) P/R/F1 ([\d.]+)/([\d.]+)/([\d.]+)")


def parse_log(path):
    out = {}
    text = Path(path).read_text(encoding="utf-8")
    # older logs wrap the IoU0.75 half onto its own line
    text = re.sub(r"\n\s+IoU0\.75:", "  ||  IoU0.75:", text)
    for m in LINE.finditer(text):
        sc = m.group(1).rstrip("0").rstrip(".") if "." in m.group(1) else m.group(1)
        out[m.group(1)] = {}
        for iou, blob in (("0.5", m.group(2)), ("0.75", m.group(3))):
            out[m.group(1)][iou] = {("solar_panel" if c == "solar_pa" else c): {"precision": float(p), "recall": float(r), "f1": float(f)} for c, p, r, f in CLS.findall(blob)}
    return out


def scaled(run, rawtag):
    j = EX / "scaled" / f"{run}.json"
    if j.exists():
        return json.loads(j.read_text())["results"]
    if rawtag and (EX / "raw" / f"scaled_eval_{rawtag}.log").exists():
        return parse_log(EX / "raw" / f"scaled_eval_{rawtag}.log")
    return {}


def get(res, scale, iou, cls, key):
    for s in res:
        if abs(float(s) - scale) < 1e-6:
            return res[s].get(str(iou), {}).get(cls, {}).get(key)
    return None


def main():
    rows = []
    for run, (tag, rawtag) in RUNS.items():
        d = CK / run
        if not (d / "results.csv").exists():
            continue
        r = pd.read_csv(d / "results.csv"); r.columns = [c.strip() for c in r.columns]
        a = yaml.safe_load((d / "args.yaml").read_text()) if (d / "args.yaml").exists() else {}
        fit = 0.1 * r["metrics/mAP50(M)"] + 0.9 * r["metrics/mAP50-95(M)"]; res = scaled(run, rawtag)
        row = {"run": tag, "epochs": f"{len(r)}/{a.get('epochs', '?')}", "imgsz": a.get("imgsz"), "scale_aug": a.get("scale"),
               "data": Path(str(a.get("data", ""))).parent.name, "best_epoch": int(r["epoch"].iloc[fit.idxmax()]) if "epoch" in r else int(fit.idxmax()) + 1,
               "val_mAP50-95(M)": round(float(r["metrics/mAP50-95(M)"].iloc[-1]), 3)}
        for sc in (1.0, 0.7, 0.5, 0.35):
            row[f"hot_R@x{sc}"] = get(res, sc, 0.5, "hotspot", "recall"); row[f"hot_F1@x{sc}"] = get(res, sc, 0.5, "hotspot", "f1")
        row["panel_F1@x0.35_iou0.5"] = get(res, 0.35, 0.5, "solar_panel", "f1"); row["panel_F1@x0.35_iou0.75"] = get(res, 0.35, 0.75, "solar_panel", "f1")
        rows.append(row)
    for stem, tag, enc, split, thr in EXTRA:
        j = EX / "scaled" / f"{stem}.json"
        if not j.exists():
            continue
        res = json.loads(j.read_text())["results"]
        if thr is not None:  # multi-threshold file: keys look like "0.5@thr0.7"
            res = {k.split("@")[0]: v for k, v in res.items() if k.endswith(f"@thr{thr}")}
        row = {"run": tag, "data": split, "encoder": enc}
        for sc in (1.0, 0.7, 0.5, 0.35):
            row[f"hot_R@x{sc}"] = get(res, sc, 0.5, "hotspot", "recall"); row[f"hot_P@x{sc}"] = get(res, sc, 0.5, "hotspot", "precision"); row[f"hot_F1@x{sc}"] = get(res, sc, 0.5, "hotspot", "f1")
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(EX / "results.csv", index=False)
    base = df.iloc[0]
    for c in ("hot_R@x0.5", "hot_R@x0.35", "hot_F1@x0.5", "hot_F1@x0.35"):
        df[f"d_{c}"] = df[c] - base[c]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(df[["run", "epochs", "imgsz", "scale_aug", "data", "val_mAP50-95(M)", "hot_R@x1.0", "hot_R@x0.7", "hot_R@x0.5", "hot_R@x0.35", "hot_F1@x0.5", "hot_F1@x0.35", "panel_F1@x0.35_iou0.75"]].to_string(index=False))
    print("\nDINOv3 sweep / strict-split control (hotspot, IoU0.5):")
    dino = df[df["run"].str.contains("DINOv3|strict")]
    print(dino[["run", "data"] + [f"hot_{m}@x{sc}" for sc in (1.0, 0.5, 0.35) for m in ("R", "P", "F1")]].round(2).to_string(index=False))
    print("\ndelta vs baseline (hotspot):")
    print(df[["run", "d_hot_R@x0.5", "d_hot_R@x0.35", "d_hot_F1@x0.5", "d_hot_F1@x0.35"]].round(2).to_string(index=False))
    sub = EX / "submissions.json"
    if sub.exists():
        s = pd.DataFrame(json.loads(sub.read_text()))
        print("\nleaderboard submissions:"); print(s.to_string(index=False))
    cols = list(df.columns); t = df.round(3).astype(object).where(df.notna(), "")
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
    (EX / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
