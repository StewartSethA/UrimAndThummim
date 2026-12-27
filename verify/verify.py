#!/usr/bin/env python3
"""Compare reproduced maps and images with the submission, pixel by pixel.
1. Every file named in expected_pixels.json that is found under the DIRs: SHA-256 of its decoded pixels (PNG bytes may differ with the zlib
   version; pixels must not).  "{MESH}" in a name stands for the mesh directory name (--mesh-name, default: basename of $MESH).
2. consensus_max__bbox_r8832_c57800.png, if found: count of pixels that differ from the submitted ink map
   (submitted_consensus_max__bbox_r8832_c57800__upright.png, stored turned 180 degrees for reading) and the largest difference.  The ink inference autotunes cuDNN kernels per run, so a re-run moves about 0.05-0.07 % of strip pixels by +-1 grey
   level; --deterministic runs are bit-equal to each other.
usage: verify.py DIR [DIR ...] [--mesh-name NAME]"""
import hashlib, json, os, sys
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
HERE = os.path.dirname(os.path.abspath(__file__)); av = sys.argv[1:]
mesh = os.path.basename(os.path.normpath(os.environ.get("MESH", ""))) or None
if "--mesh-name" in av: i = av.index("--mesh-name"); mesh = av[i + 1]; del av[i:i + 2]
E = {k.replace("{MESH}", mesh or "{MESH}"): v for k, v in json.load(open(os.path.join(HERE, "expected_pixels.json"))).items()}
found = {}
for d in av:
    for root, _, files in os.walk(d):
        for f in files:
            if f in E or f == "consensus_max__bbox_r8832_c57800.png": found.setdefault(f, os.path.join(root, f))
ok = True
for name, exp in E.items():
    if name not in found: print(f"  -      {name}: not found"); continue
    a = np.asarray(Image.open(found[name])); h = hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    same = list(a.shape) == exp["shape"] and h == exp["pixel_sha256"]; ok &= same
    print(f"  {'EQUAL ' if same else 'DIFFER'} {name}  ({found[name]}, shape {list(a.shape)})")
if "consensus_max__bbox_r8832_c57800.png" in found:
    a = np.asarray(Image.open(found["consensus_max__bbox_r8832_c57800.png"])).astype(np.int16); b = np.asarray(Image.open(os.path.join(HERE, "submitted_consensus_max__bbox_r8832_c57800__upright.png")))[::-1, ::-1].astype(np.int16)
    d = np.abs(a - b); print(f"  ink map vs submitted: {int((d > 0).sum())} of {d.size} px differ ({100 * (d > 0).mean():.4f} %), largest difference {int(d.max())} grey levels")
print("ALL FOUND FILES PIXEL-EQUAL" if ok else "SOME FILES DIFFER")
sys.exit(0 if ok else 1)
