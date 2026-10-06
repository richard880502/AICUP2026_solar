"""Thin client for a vLLM (OpenAI-compatible) server. No fine-tuning: the VLM is used off the shelf.

    VLLM_BASE_URL   default http://localhost:8000/v1
    VLLM_MODEL      served-model-name; if unset the first model from /v1/models is used
    VLLM_API_KEY    optional

Images go in as base64 data URLs (``image_part``). Structured output is requested with
``response_format=json_schema``; servers that reject it (HTTP 400) are retried without it and the
JSON is parsed out of the text, so the caller always gets a dict or an explicit error.
"""
from __future__ import annotations

import base64
import json
import os
import re

import cv2
import numpy as np
import requests


def image_part(img_rgb: np.ndarray, quality: int = 90, max_side: int | None = None) -> dict:
    """OpenAI-style ``image_url`` content part from an RGB uint8 array."""
    if max_side and max(img_rgb.shape[:2]) > max_side:
        s = max_side / max(img_rgb.shape[:2])
        img_rgb = cv2.resize(img_rgb, (round(img_rgb.shape[1] * s), round(img_rgb.shape[0] * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()}}


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def parse_json(text: str) -> dict:
    """First JSON object in ``text`` (models sometimes wrap it in prose or code fences)."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except json.JSONDecodeError:
                    break
        start = text.find("{", start + 1)
    raise ValueError(f"no JSON object found in model output: {text[:200]!r}")


class VlmClient:
    def __init__(self, base_url: str | None = None, model: str | None = None, api_key: str | None = None, timeout: float = 180):
        self.base_url = (base_url or os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")).rstrip("/")
        self.model = model or os.environ.get("VLLM_MODEL")
        self.api_key = api_key or os.environ.get("VLLM_API_KEY")
        self.timeout = timeout

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def models(self) -> list[str]:
        r = requests.get(f"{self.base_url}/models", headers=self._headers(), timeout=self.timeout)
        r.raise_for_status()
        return [m["id"] for m in r.json()["data"]]

    def chat(self, content: list[dict], system: str | None = None, max_tokens: int = 300,
             temperature: float = 0.0, json_schema: dict | None = None) -> str:
        """One user turn made of text/image parts; returns the assistant text."""
        if self.model is None:
            self.model = self.models()[0]
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if json_schema is not None:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": json_schema, "strict": True}}
        r = requests.post(f"{self.base_url}/chat/completions", json=body, headers=self._headers(), timeout=self.timeout)
        if r.status_code == 400 and json_schema is not None:  # server without structured-output support
            body.pop("response_format")
            r = requests.post(f"{self.base_url}/chat/completions", json=body, headers=self._headers(), timeout=self.timeout)
        if r.status_code != 200:
            raise RuntimeError(f"vLLM HTTP {r.status_code}: {r.text[:500]}")
        return r.json()["choices"][0]["message"]["content"]

    def ask_json(self, content: list[dict], schema: dict, **kw) -> dict:
        return parse_json(self.chat(content, json_schema=schema, **kw))
