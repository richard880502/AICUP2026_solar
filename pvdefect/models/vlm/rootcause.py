"""Root-cause text generation with an off-the-shelf VLM (no fine-tuning): prompt, request, CLIP retrieval helper.

Shared by scripts/text/vlm_text_eval.py (offline comparison) and scripts/text/make_text_submission.py (test submission),
so the prompt that is evaluated is exactly the prompt that is submitted.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from pvdefect.models.vlm.client import VlmClient, image_part, text_part

NAME = {"crack": "破損／裂痕", "hotspot": "熱斑"}
VIEW = {"EO": "可見光影像", "IR": "熱紅外線影像"}
SCHEMA = {"type": "object", "properties": {"root_cause": {"type": "string"}}, "required": ["root_cause"]}


def prompt(label: str, modality: str, examples: list[str] | None) -> str:
    p = (f"你是太陽能板檢測專家。下面是一片已確認有「{NAME[label]}」的太陽能板（{VIEW[modality]}）。"
         "圖1是整張影像（紅框為該板），圖2是該板的裁切圖，圖3是疊上紅色標示的裁切圖。\n")
    if examples:
        p += "以下是其他相似樣本的標準根因寫法，僅供參考用語與風格，不要照抄：\n" + "\n".join(f"{i+1}. {e}" for i, e in enumerate(examples)) + "\n"
    p += "請用一句繁體中文寫出這片板最可能的根因（約 20–40 字，語氣為分析推測，例如「研判…」「推測…」）。只回傳 JSON：{\"root_cause\": \"...\"}"
    return p


def ask(client: VlmClient, label: str, modality: str, roi, examples: list[str] | None) -> str:
    """One root-cause sentence ('' if the server failed twice). ``roi`` is a build_rois.RoiImages."""
    parts = [text_part(prompt(label, modality, examples)), image_part(roi.global_view), image_part(roi.crop), image_part(roi.overlay)]
    for _ in range(2):
        try:
            return client.ask_json(parts, SCHEMA, max_tokens=120, temperature=0.0).get("root_cause", "").strip()
        except Exception:
            time.sleep(2)
    return ""


def distinct(seq, k: int) -> list:
    out: list = []
    for r in seq:
        if r not in out:
            out.append(r)
        if len(out) == k:
            break
    return out


class ClipEmbedder:
    """L2-normalised CLIP image embeddings of RGB crops (cosine retrieval)."""

    def __init__(self, name: str = "openai/clip-vit-base-patch32"):
        from transformers import CLIPModel, CLIPProcessor

        self.dev = "cuda:0" if torch.cuda.is_available() and torch.cuda.mem_get_info(0)[0] > 2.5e9 else "cpu"
        self.model = CLIPModel.from_pretrained(name).to(self.dev).eval()
        self.proc = CLIPProcessor.from_pretrained(name)

    @torch.no_grad()
    def __call__(self, crops: list[np.ndarray], batch: int = 32) -> np.ndarray:
        out = []
        for b in range(0, len(crops), batch):
            x = self.proc(images=crops[b:b + batch], return_tensors="pt").to(self.dev)
            e = self.model.get_image_features(**x)
            e = e.pooler_output if hasattr(e, "pooler_output") else e
            out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out)
