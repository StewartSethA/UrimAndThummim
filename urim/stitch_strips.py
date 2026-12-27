#!/usr/bin/env python3
"""Join column strips of one region (same rows, columns overlapping) into one uint8 map.
Weight 1 inside a strip and a linear ramp (i + 0.5) / overlap across each overlap with the previous strip (the two weights sum to 1); the result is
rounded to uint8 strip by strip.
usage: stitch_strips.py OUT.png X0:STRIP0.png X1:STRIP1.png ...   (Xk = the canvas column where strip k starts; strips are rect-sized maps of
       the same rows, as written by ink_infer.py; the output starts at the first strip's column)"""
import sys
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
out_png = sys.argv[1]; J = sorted((int(s.split(":", 1)[0]), s.split(":", 1)[1]) for s in sys.argv[2:])
S = [(x0, np.asarray(Image.open(p))) for x0, p in J]; H = S[0][1].shape[0]; assert all(m.shape[0] == H for _, m in S), "strips must share their rows"
X0 = S[0][0]; X1 = max(x0 + m.shape[1] for x0, m in S)
out = np.zeros((H, X1 - X0), np.uint8); prev = None
for x0, m in S:
    x1 = x0 + m.shape[1]; ov = (prev - x0) if prev is not None and prev > x0 else 0
    if ov:
        w = ((np.arange(ov) + .5) / ov).astype(np.float32)[None, :]
        out[:, x0 - X0:x0 - X0 + ov] = np.round(out[:, x0 - X0:x0 - X0 + ov].astype(np.float32) * (1 - w) + m[:, :ov].astype(np.float32) * w).astype(np.uint8)
        out[:, x0 - X0 + ov:x1 - X0] = m[:, ov:]
    else: out[:, x0 - X0:x1 - X0] = m
    prev = x1
Image.fromarray(out).save(out_png); print("wrote", out_png, out.shape, "mean", round(float(out.mean()), 2), "max", int(out.max()))
