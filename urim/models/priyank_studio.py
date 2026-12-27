"""Manifest plugin for Priyank Aranke's Studio ink model (github.com/priyankaranke/vesuvius-studio-multiscroll-cpt; weights CC BY-NC 4.0, code MIT).
Model: DeepResidualUNet(deeper=False) from the author's hf/model.py, 223,355,921 parameters, input (B, 1, 16, H, W), output (B, 1, H, W)
logits.  The author's preprocessing (hf/inference.py): uint8 stack [16, H, W] -> clamp(0, 200) / 255 -> float; 128 px windows.
The renderer hands this plugin raw uint8 windows (B, 17, P, P), plane index 8 = the mesh surface (offsets -8..+8 voxels along the normal).
The model's depth order is the published surface-volume order (model plane k = surface layer label_z - 8 + k), so on the fwd face its 16 planes are
indices 0..15 (offsets -8..+7): config.plane_order 'up' (default).  'down' = indices 16..1, the same stack as 'up' on the rev face (rev = the 17
planes reversed), so `--faces fwd,rev` with 'up' covers both physical faces.  PHerc0125's inked face is the rev face.
Output: sigmoid of the logits, (B, P, P); windows with no CT data are 0.  manifest.config: code_dir (the author's hf/ folder), plane_order ('up' |
'down'), amp ('fp16' default | 'bf16' | 'fp32').  compiled(): the same model through torch.compile(net, dynamic=False)."""
import sys, torch
from safetensors.torch import load_file


class StudioWindowModel:
    def __init__(self, m, device):
        cfg = dict(m.get("config") or {})
        sys.path.insert(0, cfg["code_dir"])
        from model import DeepResidualUNet                                    # his file, unchanged
        net = DeepResidualUNet(deeper=False)
        net.load_state_dict(load_file(str(m["ckpt"]), device="cpu"), strict=True)
        self.net = net.eval().to(device); self.device = device; self.m = m
        order = cfg.get("plane_order", "up")
        assert order in ("up", "down"), order
        self.idx = list(range(0, 16)) if order == "up" else list(range(16, 0, -1))      # up: offsets -8..+7 (his published-order planes); down: +8..-7
        self.amp = cfg.get("amp", "fp16")
        self.side = dict(family=m["family"], params=sum(p.numel() for p in net.parameters()), plane_indices=self.idx, plane_order=order, amp=self.amp,
                         normalisation="clamp(0,200)/255 (his hf/inference.py)", source="priyankaranke/vesuvius-studio-multiscroll-cpt", licence="weights CC BY-NC 4.0, code MIT",
                         depth_order_evidence="prepare_reader.py:82 planes = slice(lz-8, lz+8) of the public surface volume in stored order; reference/orientation-reader.json forward > reverse on every row")
        self._net_c = None

    def _run(self, net, x):
        v = x[:, self.idx].float().clamp_(0, 200).div_(255)[:, None]       # (B, 1, 16, P, P)
        dt = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.amp)
        if dt is not None and x.is_cuda:
            with torch.autocast("cuda", dtype=dt): lg = net(v)
        else: lg = net(v)
        p = torch.sigmoid(lg.float())[:, 0]                                  # (B, P, P)
        p[(x == 0).all(1)] = 0                                               # no CT data: outside the rendered surface (his inference.py does the same)
        return p

    @torch.inference_mode()
    def forward(self, x):
        assert x.dtype == torch.uint8 and x.shape[1] >= 17, f"expected raw uint8 (B, 17, P, P), got {tuple(x.shape)} {x.dtype}"
        return self._run(self.net, x)

    def compiled(self):
        """the same model through torch.compile(net, dynamic=False) (one fixed window shape per run); ink_infer times it against forward()"""
        if self._net_c is None: self._net_c = torch.compile(self.net, dynamic=False)
        o = StudioWindowModel.__new__(StudioWindowModel); o.__dict__.update(self.__dict__); o.net = self._net_c; o.side = dict(self.side, compiled=True)
        o.forward = lambda x, _o=o: torch.inference_mode()(lambda: _o._run(_o.net, x))()
        return o

    __call__ = forward


def build(manifest, device):
    return StudioWindowModel(manifest, device)
