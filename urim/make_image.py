#!/usr/bin/env python3
"""Programmatic submission image for ONE region of a flattened segment (First Letters submission format).  Everything comes from the CT volume, the tifxyz mesh of the package and the ink map; nothing is drawn by hand
except what the submitter lists in rows.json (baselines) and letters.json (boxes whose size is only MEASURED and printed, never drawn over the letters).
Panels: (1) fiber-visible CT render of the surface (mean of the planes around the mesh, percentile-stretched), (2) the same with the ink map as a semi-transparent overlay.  Scale bar = 1 cm at 9.4997 um per canvas pixel.
Row baselines (rows.json: list of y in CROP pixels, after the optional rotation): 1-px lines at 45 % opacity across both panels.  Letters (letters.json: [{x0,y0,x1,y1}] in crop pixels): their px and mm size is printed in the legend.
usage: make_image.py --region ID --crop Y0 Y1 X0 X1 --ink-map PNG --mesh MESHDIR --vol ZARR --out DIR [--rot 0|180] [--rows rows.json] [--letters letters.json] [--planes 8,13]
The file is named <mesh name>__<region id>.png (+ .json provenance), so it is traceable to the exact mesh it was rendered from."""
import argparse, hashlib, json, os, subprocess, sys, time
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
Image.MAX_IMAGE_PIXELS = None
ap = argparse.ArgumentParser(); ap.add_argument("--region", required=True); ap.add_argument("--crop", type=int, nargs=4, required=True, metavar=("Y0", "Y1", "X0", "X1")); ap.add_argument("--ink-map", required=True)
ap.add_argument("--mesh", required=True, help="tifxyz mesh dir; its directory name names the image"); ap.add_argument("--vol", required=True, help="uncompressed CT zarr"); ap.add_argument("--scale", type=float, default=0.9855)
ap.add_argument("--out", required=True); ap.add_argument("--rot", type=float, default=0.0, help="degrees, counter-clockwise on screen; any angle (180 = the segment turned for reading); an off-axis angle is cropped to the largest upright rectangle inside the rotated crop"); ap.add_argument("--rows", default=None); ap.add_argument("--letters", default=None)
ap.add_argument("--planes", default="8,13", help="render planes a,b (of 21, a inclusive, b exclusive, along the surface normal, in the inked-face order) averaged for the fiber-visible panel"); ap.add_argument("--rev", type=int, default=1, help="1 = the inked face of this segment is the reversed plane order")
ap.add_argument("--layout", default="overlay", choices=["overlay", "sidebyside"], help="overlay = ONE panel, CT with the ink overlay (the submission image); sidebyside = CT and overlay panels; the CT-only and ink-only panels are also saved as separate files"); ap.add_argument("--jpeg", action="store_true", help="also save a JPEG (quality 93) of the main image for delivery"); ap.add_argument("--um-per-px", type=float, default=9.4997); ap.add_argument("--ink-gain", type=float, default=0.85, help="max opacity of the ink overlay"); a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "gpu_render"))
import render_gpu as RG


def render_rects(vol, flat, scale, rects, num_slices=17, pool_gb=3.0):
    """(rect, (num_slices, h, w) uint8) for each canvas rectangle (y0, y1, x0, x1), rendered on the GPU from the CT zarr and the mesh; card index 0"""
    res = RG.Resident(vol, group_idx=0, device=0, pool_gb=float(pool_gb), io_threads=8)
    for rect in rects:
        r = RG.render(flat, vol, "", num_slices=num_slices, tgt_scale=round(float(scale), 4), device=0, write_tif=False, io_threads=8, verbose=False, rect=tuple(int(v) for v in rect), resident=res)
        yield tuple(rect), r["out"]


y0, y1, x0, x1 = a.crop; mesh = Path(a.mesh); name = mesh.name; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
t0 = time.time(); got = None
for rect, arr in render_rects(a.vol, str(mesh), a.scale, [(y0, y1, x0, x1)], num_slices=21, pool_gb=3.0): got = arr
arr = got.cpu().numpy() if hasattr(got, "cpu") else np.asarray(got)
if a.rev: arr = arr[::-1]
p0, p1 = (int(v) for v in a.planes.split(",")); ct = arr[p0:p1].astype(np.float32).mean(0); valid = arr[(p0 + p1) // 2] > 0
lo, hi = np.percentile(ct[valid], [0.5, 99.5]) if valid.any() else (0, 255); ct8 = np.clip((ct - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8); ct8[~valid] = 0
_im = Image.open(a.ink_map); ink = np.asarray(_im) if _im.size == (ct8.shape[1], ct8.shape[0]) else np.asarray(_im)[y0:y1, x0:x1]      # a region-only map of exactly the crop size, or a full-canvas map cut at the crop
if ink.shape != ct8.shape: raise SystemExit(f"ink map crop {ink.shape} != render {ct8.shape}")
def _inscribed(w, h, ang):                                 # largest axis-aligned rectangle inside a w x h rectangle turned by ang (radians)
    if w <= 0 or h <= 0: return 0, 0
    wl, hl = (w, h) if w >= h else (h, w); sa, ca = abs(np.sin(ang)), abs(np.cos(ang))
    if hl <= 2 * sa * ca * wl or abs(sa - ca) < 1e-10: x = 0.5 * hl; wr, hr = (x / sa, x / ca) if w >= h else (x / ca, x / sa)
    else: cos2 = ca * ca - sa * sa; wr, hr = (w * ca - h * sa) / cos2, (h * ca - w * sa) / cos2
    return wr, hr
def _turn(arr, deg, resample):
    if deg % 360 == 0: return arr
    if deg % 180 == 0: return arr[::-1, ::-1]
    im = Image.fromarray(arr).rotate(deg, resample=resample, expand=True); wr, hr = _inscribed(arr.shape[1], arr.shape[0], np.radians(deg)); cw, ch = int(wr) // 2 * 2, int(hr) // 2 * 2
    cx, cy = im.size[0] // 2, im.size[1] // 2; return np.asarray(im.crop((cx - cw // 2, cy - ch // 2, cx + cw // 2, cy + ch // 2)))
ct8 = _turn(ct8, a.rot, Image.BICUBIC); ink = _turn(ink, a.rot, Image.BICUBIC); valid = _turn((valid * 255).astype(np.uint8), a.rot, Image.NEAREST) > 127
H, W = ct8.shape; base = np.stack([ct8] * 3, -1).astype(np.float32); al = (ink.astype(np.float32) / 255.0 * a.ink_gain)[..., None]; col = np.array([255, 150, 30], np.float32)
ov = np.clip(base * (1 - al) + col * al, 0, 255).astype(np.uint8); ov[~valid] = 0; base = base.astype(np.uint8)
px_cm = 1e4 / a.um_per_px; rows = json.load(open(a.rows)) if a.rows else []; letters = json.load(open(a.letters)) if a.letters else []
for img in (base, ov):
    for yy in rows:
        if 0 <= yy < H: img[int(yy)] = (img[int(yy)].astype(np.float32) * .55 + 255 * .45).astype(np.uint8)
ov_only = a.layout == "overlay"; nP = 1 if ov_only else 2; gap, mg, foot = 24, 24, 150 + 22 * len(letters); canvas = Image.new("RGB", (W * nP + gap * (nP - 1) + 2 * mg, H + mg + foot), (16, 16, 16))
canvas.paste(Image.fromarray(ov if ov_only else base), (mg, mg))
if not ov_only: canvas.paste(Image.fromarray(ov), (mg + W + gap, mg))
Image.fromarray(base).save(out / f"{name}__{a.region}__ct_only.png"); Image.fromarray(np.where(valid[..., None], np.stack([ink] * 3, -1), 0).astype(np.uint8)).save(out / f"{name}__{a.region}__ink_only.png")
d = ImageDraw.Draw(canvas)
try: f1 = ImageFont.truetype("DejaVuSans.ttf", 26); f2 = ImageFont.truetype("DejaVuSans.ttf", 22)
except Exception: f1 = f2 = ImageFont.load_default()
yb = mg + H + 36; x_s = mg; d.rectangle([x_s, yb, x_s + int(px_cm), yb + 8], fill=(255, 255, 255)); d.text((x_s + int(px_cm) + 14, yb - 8), "1 cm", fill=(255, 255, 255), font=f1)
d.text((mg + W * nP + gap * (nP - 1) - 520, mg + H + 6), "CT surface render + ink prediction" if ov_only else "left: CT surface render   right: + ink prediction", fill=(200, 200, 200), font=f2)
leg = [f"{name}__{a.region}   canvas crop rows {y0}-{y1}, cols {x0}-{x1}   {H} x {W} px = {H * a.um_per_px / 1e3:.1f} x {W * a.um_per_px / 1e3:.1f} mm ({H * W * (a.um_per_px / 1e4) ** 2:.2f} cm2)   {a.um_per_px} um/px   rotation {a.rot:g} deg"]
for i, L in enumerate(letters): w_, h_ = L["x1"] - L["x0"], L["y1"] - L["y0"]; leg.append(f"letter {i + 1}: {w_} x {h_} px = {w_ * a.um_per_px / 1e3:.2f} x {h_ * a.um_per_px / 1e3:.2f} mm")
for i, s in enumerate(leg): d.text((mg, yb + 36 + 26 * i), s, fill=(220, 220, 220), font=f2)
fn = out / f"{name}__{a.region}.png"; canvas.save(fn)
if a.jpeg: canvas.save(out / f"{name}__{a.region}.jpg", quality=93)
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
prov = dict(image=fn.name, mesh=name, mesh_md5={f: md5(mesh / f) for f in ("x.tif", "y.tif", "z.tif", "meta.json")}, volume=a.vol, scale=a.scale, crop_canvas_px=dict(y0=y0, y1=y1, x0=x0, x1=x1), um_per_px=a.um_per_px, rotation=a.rot, planes=a.planes, rev=a.rev,
            crop_mm=[H * a.um_per_px / 1e3, W * a.um_per_px / 1e3], area_cm2=H * W * (a.um_per_px / 1e4) ** 2, ink_map=a.ink_map, ink_map_md5=md5(os.path.realpath(a.ink_map)), rows_file=a.rows, letters_file=a.letters, rows=rows, letters=letters,
            code_commit=subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), made=time.strftime("%FT%TZ", time.gmtime()), seconds=round(time.time() - t0, 1))
json.dump(prov, open(out / f"{name}__{a.region}.json", "w"), indent=1); print("wrote", fn, canvas.size, "area cm2", round(prov["area_cm2"], 2), "valid frac", round(float(valid.mean()), 3))
