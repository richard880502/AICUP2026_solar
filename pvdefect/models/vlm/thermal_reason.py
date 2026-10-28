"""Selects hotspot reason groups with the scored visual prompt protocol.

Example:
    group = choose(server, image_bgr, polygon, paired_crack=False)

The VLM sees a red outlined context and enlarged panel. It changes reason
text only; detection, geometry and selection remain model decisions.
"""

import base64
import re
from typing import Any

import cv2
import numpy as np

SYSTEM = "你是太陽能電廠的無人機巡檢工程師，熟悉光伏熱影像與可見光檢測。只回答一個編號。"
CATEGORIES = (
    ("hotspot/隱裂或電性異常", "面板內只有局部的小熱點（點狀或一小塊），可見光影像中該處外觀正常"),
    ("hotspot/模組板破裂", "同一位置的可見光影像可看到面板破裂；熱區常呈不規則形狀"),
    ("hotspot/旁路二極體或電池串", "面板約三分之一寬度的長條區域整段均勻偏熱（一整串電池），而不是單一亮點"),
    ("hotspot/電池片裂紋", "單一片電池（面板上的一個方格）整片偏熱，或有沿裂紋分布的熱紋"),
)


def resize_tile(image: np.ndarray) -> np.ndarray:
    """Uses the historical 256-pixel height and cubic interpolation."""
    if not image.size:
        raise ValueError("Reason tile crop is empty")
    width = max(16, round(image.shape[1] * 256 / image.shape[0]))
    return cv2.resize(image, (width, 256), interpolation=cv2.INTER_CUBIC)


def outlined_context(
    image: np.ndarray,
    polygon: np.ndarray,
    bounds: np.ndarray,
) -> np.ndarray:
    """Crops the historical margin and outlines the original polygon."""
    left, top = bounds[0]
    right, bottom = bounds[1]
    margin = max(right - left, bottom - top) * 1.5 + 24
    context_left = int(max(0, left - margin))
    context_top = int(max(0, top - margin))
    context_right = int(min(image.shape[1], right + margin))
    context_bottom = int(min(image.shape[0], bottom + margin))
    context = image[
        context_top:context_bottom,
        context_left:context_right,
    ].copy()
    cv2.polylines(
        context,
        [(polygon - [context_left, context_top]).astype(np.int32)],
        True,
        (0, 0, 255),
        2,
    )
    return context


def make_tile(image: np.ndarray, points: list[Any]) -> np.ndarray:
    """Builds the exact historical BGR context/panel montage."""
    polygon = np.asarray(points, dtype=np.float32)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
        raise ValueError("Expected at least three polygon vertices")
    if not np.isfinite(polygon).all():
        raise ValueError("Reason polygon has nonfinite coordinates")
    # Bounds use original float values, matching the scored crop protocol.
    precise = np.asarray(points, dtype=float)
    left, top = precise.min(axis=0)
    right, bottom = precise.max(axis=0)
    height, width = image.shape[:2]
    context = outlined_context(
        image,
        polygon,
        np.array([[left, top], [right, bottom]]),
    )
    panel = image[
        int(max(0, top)):int(min(height, bottom)) + 1,
        int(max(0, left)):int(min(width, right)) + 1,
    ]
    return np.hstack([
        resize_tile(context),
        np.full((256, 6, 3), 255, np.uint8),
        resize_tile(panel),
    ])


def prompt(paired_crack: bool) -> str:
    """Preserves the scored hotspot prompt and option ordering."""
    options = "\n".join(
        f"{index}. {description}"
        for index, (_, description) in enumerate(CATEGORIES, 1)
    )
    other = "可見光影像中有偵測到破裂(crack)" if paired_crack else "沒有偵測到異常"
    return (
        "這是一張熱影像(IR)：左邊是周圍區域，紅框是待判斷的熱點面板；右邊是該面板放大。\n"
        f"同編號的另一張影像：{other}。\n請依影像判斷最可能的成因類別：\n"
        f"{options}\n只回答編號。"
    )


def choose(
    server: Any,
    image: np.ndarray,
    points: list[Any],
    paired_crack: bool,
) -> str:
    """Returns a parsed reason group, raising instead of using a fallback."""
    success, encoded = cv2.imencode(
        ".jpg",
        make_tile(image, points),
        [cv2.IMWRITE_JPEG_QUALITY, 92],
    )
    if not success:
        raise ValueError("Reason tile JPEG encoding failed")
    encoded_text = base64.b64encode(encoded.tobytes()).decode()
    url = "data:image/jpeg;base64," + encoded_text
    response = server.chat(
        [
            {"type": "text", "text": prompt(paired_crack)},
            {"type": "image_url", "image_url": {"url": url}},
        ],
        system=SYSTEM,
        max_tokens=8,
        temperature=0,
    )
    match = re.search(r"\d", response or "")
    number = int(match.group()) if match else 0
    if not 1 <= number <= len(CATEGORIES):
        raise ValueError(f"Unparseable hotspot cause response: {response!r}")
    return CATEGORIES[number - 1][0]
