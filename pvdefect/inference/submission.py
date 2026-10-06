"""Build / validate the competition submission JSON.

Format (from the official ``make_submission.py``): one entry per test image key, e.g.
``test/EO/image/test_001.jpg`` and ``test/IR/image/test_001.jpg`` are separate keys; each
value is a list of ``{"label", "points", "reason"?}``. ``reason`` is required for
hotspot/crack (blank = 0 text score) and ignored for solar_panel.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np


def obj(label: str, points: np.ndarray, reason: str | None = None, ndigits: int = 1) -> dict:
    o = {"label": label, "points": np.round(np.asarray(points, float), ndigits).tolist()}
    if label != "solar_panel":
        o["reason"] = reason or ""
    return o


def write_submission(preds: dict[str, list[dict]], keys: list[str], path: str | Path) -> None:
    """``preds`` may omit keys; every test key is written so nothing is silently dropped."""
    unknown = set(preds) - set(keys)
    if unknown:
        raise KeyError(f"{len(unknown)} prediction keys are not test keys, e.g. {sorted(unknown)[:3]}")
    Path(path).write_text(
        json.dumps({k: preds.get(k, []) for k in keys}, ensure_ascii=False), encoding="utf-8"
    )


def official_check(submission: str | Path, make_submission_py: str | Path, keys: list[str]) -> list[str]:
    """Run the organiser's own format checker (``check()`` from make_submission.py)."""
    spec = importlib.util.spec_from_file_location("official_make_submission", make_submission_py)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check(str(submission), keys)
