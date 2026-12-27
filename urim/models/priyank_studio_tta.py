"""Rotation test-time augmentation around the Priyank Studio plugin: each window batch (B, 17, P, P) uint8 is run at 0/90/180/270 degrees
(torch.rot90 over the lateral axes); every output (B, P, P) is rotated back and the four probabilities are averaged.  manifest.config.tta = 'rot4'
(default) | 'none'.  Use builder "priyank_studio_tta:build"."""
import torch
from priyank_studio import StudioWindowModel


class TTA:
    def __init__(self, base, k=4):
        self.base, self.k = base, k; self.side = dict(base.side, tta="rot%d" % k)

    @torch.inference_mode()
    def forward(self, x):
        acc = 0
        for r in range(self.k):
            p = self.base.forward(torch.rot90(x, r, dims=(2, 3)) if r else x)
            acc = acc + (torch.rot90(p, -r, dims=(1, 2)) if r else p)
        return acc / self.k

    def compiled(self):
        return TTA(self.base.compiled(), self.k)

    __call__ = forward


def build(manifest, device):
    base = StudioWindowModel(manifest, device); t = str((manifest.get("config") or {}).get("tta", "rot4"))
    return base if t == "none" else TTA(base, 4)
