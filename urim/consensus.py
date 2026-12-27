#!/usr/bin/env python3
"""Per-map percentile consensus of two or more ink maps of the same region.
Each map is stretched over the region's valid pixels (valid = the first map > 0) so that its 1st percentile maps to 0 and its 99.5th to 1
(clipped); the stretched maps are combined pixel by pixel (max: most complete; mean: balanced; geo: geometric mean; nor: noisy-OR), written as
round(255 v) uint8 with invalid pixels 0.  A map covering less than 20 % of the valid pixels is dropped and reported.
usage: consensus.py OP OUT.png MAP1.png MAP2.png [...]      (OP = max | mean | geo | nor; all maps cut to the same canvas box; MAP1 defines validity;
       a file named *__upright.png is stored turned 180 degrees and is turned back at load)"""
import sys
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
op, out_png, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
def load(p):
    a = np.asarray(Image.open(p))
    return np.ascontiguousarray(a[::-1, ::-1]) if p.endswith("__upright.png") else a      # maps stored upright for reading (turned 180 degrees) are turned back to the canvas frame
maps = [load(p) for p in paths]; assert all(m.shape == maps[0].shape for m in maps), "maps must have the same shape"
valid = maps[0] > 0
cov = [float((m[valid] > 0).mean()) for m in maps]; keep = [i for i, c in enumerate(cov) if c >= 0.2]
print("coverage (share of valid px > 0):", dict(zip(paths, [round(c, 3) for c in cov])), "-> used", [paths[i] for i in keep])
maps = [maps[i] for i in keep]; assert len(maps) >= 2, "fewer than 2 usable maps"
def stretch(m):
    lo, hi = np.percentile(m[valid], [1, 99.5]); print("  stretch", int(lo), int(hi)); return np.clip((m.astype(np.float32) - lo) / max(hi - lo, 1.0), 0, 1)
X = [stretch(m) for m in maps]; n = len(X)
v = dict(geo=lambda: np.prod(X, 0) ** (1.0 / n), mean=lambda: sum(X) / n, nor=lambda: 1 - np.prod([1 - x for x in X], 0), max=lambda: np.max(X, 0))[op]()
o = np.round(v * 255).astype(np.uint8); o[~valid] = 0
Image.fromarray(o).save(out_png); print("wrote", out_png, o.shape, "mean over valid", round(float(o[valid].mean()), 2), "share >= 128", round(float((o[valid] >= 128).mean()), 4))
