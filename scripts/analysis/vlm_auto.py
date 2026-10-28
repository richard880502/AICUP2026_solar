"""Automate the 'judge the panel tile' decision with an open VLM (zero / few-shot, no training).

Each tile = [context window with the panel outlined | rectified panel | panel minus neighbour median].  The model answers Yes/No to "is this a hotspot panel"; the score is
logit(Yes) - logit(No) of the first answer token, so a ranking (AUC) and a threshold-free top-N selection are possible.  Calibration / evaluation uses TRAIN labels only (the blind quiz of
vlm_tiles.py quiz, seed 7, plus its few-shot references from other train images).  The same function scores the test pool later.

    python scripts/analysis/vlm_auto.py quiz --model /tmp2/richard/models/qwen25vl_solar_pv --shots 0 --device cuda:0
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

OUT = Path("data/cache/vlm")
CRITERION = (
    "Each image shows ONE solar panel from an infrared (thermal) photo of a solar-farm array, as three parts: LEFT = a context window with the panel outlined in red; "
    "MIDDLE = the panel straightened (brighter = hotter); RIGHT = the panel minus the median of the neighbouring panels (mid-grey = same as neighbours, bright = hotter than neighbours).\n"
    "A HOTSPOT panel has a distinct LOCAL bright spot, strip or bright block on that panel (a small round spot, a vertical strip, a rectangular block of cells, or the whole panel clearly "
    "hotter than its neighbours) that stands out inside the panel itself.\n"
    "NOT a hotspot: a smooth brightness gradient across the panel, a whole column or row of panels that are all equally bright, glare along the panel edge or frame, "
    "or tiny regular dots that look the same on every panel.\n"
    "Is the outlined panel a hotspot panel? Answer with exactly one word: Yes or No.")


def load_model(path, device):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(path); model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16).to(device).eval(); return proc, model


def up(im, f=2):
    return im.resize((im.width * f, im.height * f), Image.BICUBIC)


def build_messages(refs, shots):
    """few-shot conversation: shots hot + shots normal references (alternating), then the query image is appended by the caller."""
    msgs = [{"role": "system", "content": [{"type": "text", "text": CRITERION}]}]
    if shots:
        hot = [r for r in refs if r[0] == 1][:shots]; nor = [r for r in refs if r[0] == 0][:shots]
        for (l1, im1), (l0, im0) in zip(hot, nor):
            for lab, im in ((1, im1), (0, im0)):
                msgs += [{"role": "user", "content": [{"type": "image", "image": up(im)}, {"type": "text", "text": "Is the outlined panel a hotspot panel?"}]}, {"role": "assistant", "content": [{"type": "text", "text": "Yes" if lab else "No"}]}]
    return msgs


@torch.no_grad()
def score_tiles(proc, model, tiles, refs, shots, device):
    tok = proc.tokenizer; yes = [tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes")]; no = [tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No")]; out = []
    for t in tiles:
        msgs = build_messages(refs, shots) + [{"role": "user", "content": [{"type": "image", "image": up(t)}, {"type": "text", "text": "Is the outlined panel a hotspot panel?"}]}]
        inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(device)
        lg = model(**inp).logits[0, -1].float(); out.append(float(torch.logsumexp(lg[yes], 0) - torch.logsumexp(lg[no], 0)))
    return np.array(out)


def score_tiles_api(tiles, refs, shots, url, name, workers=8):
    """same score through an OpenAI-compatible server (vLLM container): logprobs of the first answer token."""
    import base64
    import io
    from concurrent.futures import ThreadPoolExecutor

    import requests

    def b64(im):
        buf = io.BytesIO(); up(im).save(buf, "PNG"); return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    def msgs_for(t):
        m = [{"role": "system", "content": CRITERION}]
        if shots:
            hot = [r for r in refs if r[0] == 1][:shots]; nor = [r for r in refs if r[0] == 0][:shots]
            for (_, im1), (_, im0) in zip(hot, nor):
                for lab, im in ((1, im1), (0, im0)):
                    m += [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64(im)}}, {"type": "text", "text": "Is the outlined panel a hotspot panel?"}]}, {"role": "assistant", "content": "Yes" if lab else "No"}]
        return m + [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": b64(t)}}, {"type": "text", "text": "Is the outlined panel a hotspot panel?"}]}]
    def one(t):
        r = requests.post(url + "/v1/chat/completions", json={"model": name, "messages": msgs_for(t), "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20}, timeout=300).json()
        top = {d["token"].strip(): d["logprob"] for d in r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]}
        y = [v for k, v in top.items() if k.lower() == "yes"]; n = [v for k, v in top.items() if k.lower() == "no"]
        return (np.logaddexp.reduce(y) if y else -20.0) - (np.logaddexp.reduce(n) if n else -20.0)
    with ThreadPoolExecutor(workers) as ex: return np.array(list(ex.map(one, tiles)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["quiz"]); ap.add_argument("--model", default=None); ap.add_argument("--api", default=None, help="http://localhost:8288 (vLLM container)"); ap.add_argument("--api-name", default="qwen3-vl-30b-a3b-instruct-fp8"); ap.add_argument("--shots", type=int, default=0); ap.add_argument("--device", default="cuda:0"); a = ap.parse_args()
    truth = {int(k): v for k, v in json.load(open(OUT / "quiz_truth.json")).items()}
    tiles = [Image.open(OUT / "quiz_tiles" / f"{q:03d}.png").convert("RGB") for q in range(len(truth))]
    refs = [(int(Path(f).stem.split("_")[1]), Image.open(f).convert("RGB")) for f in sorted(glob.glob(str(OUT / "ref_tiles" / "*.png")))]
    if a.api: s = score_tiles_api(tiles, refs, a.shots, a.api, a.api_name); a.model = a.api_name
    else: proc, model = load_model(a.model, a.device); s = score_tiles(proc, model, tiles, refs, a.shots, a.device)
    y = np.array([truth[q]["label"] for q in range(len(truth))]); typ = np.array([truth[q]["type"] for q in range(len(truth))])
    from sklearn.metrics import average_precision_score, roc_auc_score
    mine = {}
    for f in sorted(glob.glob(str(OUT / "quiz_judgments_0*.json"))): mine.update({int(k): v for k, v in json.load(open(f)).items()})
    m = np.array([mine[q] for q in range(len(truth))]); order = np.argsort(-s); n_hot = int(y.sum()); top = np.zeros(len(y), bool); top[order[:n_hot]] = True
    f1 = lambda p: 2 * (p & (y == 1)).sum() / max(p.sum() + y.sum(), 1)
    print(f"[{Path(a.model).name} shots={a.shots}] quiz n={len(y)} hot={n_hot}: AUROC {roc_auc_score(y, s):.3f} AP {average_precision_score(y, s):.3f} | top-{n_hot} F1 {f1(top):.2f} (precision {(top & (y == 1)).sum() / n_hot:.2f}) | best-threshold F1 {max(f1(s >= t) for t in np.unique(s)):.2f}")
    print("   per type AUROC: " + " ".join(f"{t} {roc_auc_score(y[(typ == t) | (y == 0)], s[(typ == t) | (y == 0)]):.3f}" for t in ("point", "spread", "area")) + f" | Claude (me) AUROC {roc_auc_score(y, m):.3f}")
    np.save(OUT / f"quiz_scores_{Path(a.model).name}_s{a.shots}.npy", s)


if __name__ == "__main__":
    main()
