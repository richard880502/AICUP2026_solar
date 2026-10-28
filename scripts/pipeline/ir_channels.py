"""Three-channel IR representation (instead of one grey channel copied three times).

  R = grey
  G = grey - median_blur(grey, 31)   "how much warmer than its surroundings" (~panel-scale neighbourhood), centred at 128, x2
  B = robust z of the image: (grey - median) / (1.4826 MAD), clipped to +-4  -> 0..255   (undoes per-image auto-stretch)
Black background stays 0 in every channel.
"""
import cv2
import numpy as np


def three_channel(g):
    g = g.astype(np.uint8); m = g > 5; gf = g.astype(np.float32)
    bg = cv2.medianBlur(g, 31).astype(np.float32); G = np.clip(128 + 2 * (gf - bg), 0, 255)
    v = gf[m] if m.sum() > 50 else gf.ravel(); med = np.median(v); mad = np.median(np.abs(v - med)) * 1.4826 + 1e-3; B = (np.clip((gf - med) / mad, -4, 4) + 4) / 8 * 255
    out = np.stack([B, G, gf], -1)  # OpenCV BGR order -> R = grey, G = neighbour difference, B = robust z
    out[~m] = 0
    return out.astype(np.uint8)
