"""Chunked Ultralytics prediction.

Passing a long list of paths to ``model.predict`` in one call made GPU memory scale with
the list length on this setup (24 images: 2.4 GiB, 233 images: 20.7 GiB at the very first
result, constant afterwards, so not a leak; lowering ``batch`` did not change it). On a
shared GPU that is fatal, so predict in small chunks and memory stays bounded.
"""
from __future__ import annotations

from typing import Iterator, Sequence


def predict_chunked(model, paths: Sequence[str], chunk: int = 16, **kw) -> Iterator:
    """Yield one Results per path, in order. ``kw`` goes to ``model.predict`` (stream is forced on)."""
    kw.setdefault("verbose", False)
    kw["stream"] = True
    for i in range(0, len(paths), chunk):
        yield from model.predict(list(paths[i : i + chunk]), **kw)
