"""Extract the 16-bit radiometric payload of the DJI R-JPEG files of PV-HSD-2025 and write per-image min-max stretched 8-bit grey PNGs.

The rendered false-colour JPEG carries the raw 640x512 uint16 sensor counts in its APP3 segments (11 segments, 655360 bytes), so the grey image is
obtained without any palette inversion.  Per-image linear stretch (min -> 0, max -> 255), the same rendering the palette index of the contest's false-colour
test images implies.

    python scripts/pipeline/pvhsd_extract.py --split valid
"""
import argparse
import glob
import os
import struct

import cv2
import numpy as np


def raw16(path, shape=(512, 640)):
    b = open(path, "rb").read(); i = 2; buf = bytearray()
    while i < len(b) - 4 and b[i] == 0xFF:
        m = b[i + 1]
        if m == 0xDA: break
        L = struct.unpack(">H", b[i + 2:i + 4])[0]
        if m == 0xE3: buf += b[i + 4:i + 2 + L]
        i += 2 + L
    need = shape[0] * shape[1] * 2
    return np.frombuffer(bytes(buf[:need]), "<u2").reshape(shape) if len(buf) >= need else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="valid"); ap.add_argument("--root", default="data/external/PV-HSD-2025/dataset"); ap.add_argument("--out", default="data/cache/pvhsd")
    ap.add_argument("--pct", type=float, default=0.0, help="clip this percentile at both ends before stretching (0 = plain min-max)"); a = ap.parse_args()
    out = f"{a.out}/{a.split}_gray"; os.makedirs(out, exist_ok=True); n = bad = 0
    for f in sorted(glob.glob(f"{a.root}/{a.split}/images/*.JPG")):
        r = raw16(f)
        if r is None: bad += 1; continue
        r = r.astype(np.float32); lo, hi = (np.percentile(r, [a.pct, 100 - a.pct]) if a.pct else (r.min(), r.max()))
        cv2.imwrite(f"{out}/{os.path.basename(f).rsplit('.', 1)[0]}.png", np.clip((r - lo) / max(hi - lo, 1) * 255, 0, 255).round().astype(np.uint8)); n += 1
    print(f"{a.split}: wrote {n} grey images, {bad} files without a 640x512 raw payload")


if __name__ == "__main__":
    main()
