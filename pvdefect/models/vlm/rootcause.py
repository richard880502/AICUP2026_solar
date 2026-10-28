"""CLIP image embeddings of RGB crops (cosine retrieval), used by the text selectors in scripts/text/.

The VLM free-writing prompt that used to live here was removed: it scored worse than one fixed GT-style sentence both offline
(BERTScore proxy) and on the leaderboard (F1_TEXT 0.6656 vs 0.6931); see docs/REMOVED_METHODS.md.
"""
from __future__ import annotations

import numpy as np
import torch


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
