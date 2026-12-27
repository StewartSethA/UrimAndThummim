"""Render a uint8 ink map with the ImageJ "Fire" lookup table (black -> blue/purple -> red -> yellow -> white), alone or laid over the CT surface render.

usage: python -m urim.fire INK_MAP.png OUT.png [--rot 180] [--ct CT_RENDER.png]
The map values are used as they are (no threshold, no rescaling); 0 is black and 255 is white.
"""
import argparse

import numpy as np
from PIL import Image

# ImageJ Fire control points: (index, r, g, b), linearly interpolated over 0..255.
_FIRE = [(0, 0, 0, 0), (32, 0, 0, 115), (64, 87, 0, 185), (96, 165, 0, 147), (128, 225, 18, 37),
         (160, 255, 100, 0), (192, 255, 175, 0), (224, 255, 230, 92), (255, 255, 255, 255)]


def fire_lut():
    idx = np.array([p[0] for p in _FIRE], dtype=np.float64)
    x = np.arange(256, dtype=np.float64)
    return np.stack([np.interp(x, idx, [p[c] for p in _FIRE]) for c in (1, 2, 3)], -1).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ink_map')
    ap.add_argument('out')
    ap.add_argument('--rot', type=int, default=0, choices=(0, 180))
    ap.add_argument('--ct', help='optional CT surface render of the same box and orientation (the __ct_only.png of make_image): '
                                 'the Fire ink is laid over it with opacity = ink / 255 x --gain')
    ap.add_argument('--gain', type=float, default=0.9)
    a = ap.parse_args()
    Image.MAX_IMAGE_PIXELS = None
    m = np.asarray(Image.open(a.ink_map).convert('L'))
    if a.rot == 180:
        m = m[::-1, ::-1]
    rgb = fire_lut()[m]
    if a.ct:
        ct = np.asarray(Image.open(a.ct).convert('RGB')).astype(np.float32)
        if ct.shape[:2] != m.shape:
            raise SystemExit(f'CT render {ct.shape[:2]} and ink map {m.shape} differ in size')
        alpha = (m.astype(np.float32) / 255.0 * a.gain)[..., None]
        rgb = (ct * (1.0 - alpha) + rgb.astype(np.float32) * alpha).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(rgb).save(a.out, optimize=True)


if __name__ == '__main__':
    main()
