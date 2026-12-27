"""The ONE loop.  train, validate and predict are the same loop; what differs is which callbacks are attached (a gradient step is a callback, so predict mode simply has none).
Hooks (in this order, each callback sorted by `order`):  on_start(loop) -> per batch: on_batch_start(ctx) -> [forward] -> on_after_forward(ctx) -> on_after_loss(ctx) -> on_batch_end(ctx) -> on_end(loop).
A callback may replace ctx.x / ctx.y / ctx.origin in on_batch_start (that is how TTA expands one batch into K views of the SAME origin samples and how augmentation works) and may add anything to ctx.
Nothing is hidden in the loop: it moves the batch to the device, runs the model, calls the hooks."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable
import torch

class Callback:
    order = 0
    def on_start(self, loop): ...
    def on_batch_start(self, ctx): ...
    def on_after_forward(self, ctx): ...
    def on_after_loss(self, ctx): ...
    def on_batch_end(self, ctx): ...
    def on_end(self, loop): ...

@dataclass
class Ctx:
    """Everything a callback may need for one batch."""
    loop: "Loop"; mode: str; step: int
    x: torch.Tensor; y: torch.Tensor | None = None; w: torch.Tensor | None = None; origin: list | None = None; meta: dict = field(default_factory=dict)
    out: torch.Tensor | None = None; loss: torch.Tensor | None = None; members: torch.Tensor | None = None; maps: dict = field(default_factory=dict); extra: dict = field(default_factory=dict)

class Loop:
    def __init__(self, model: torch.nn.Module, callbacks: Iterable[Callback], device: str | torch.device = "cpu", forward: Callable | None = None):
        self.model, self.device = model.to(device), torch.device(device); self.cbs = sorted(callbacks, key=lambda c: c.order); self.forward = forward or (lambda m, x: m(x)); self.step = 0; self.t0 = time.time(); self.stop = False
    def _call(self, hook: str, arg):
        for cb in self.cbs: getattr(cb, hook)(arg)
    def run(self, batches: Iterable[dict], mode: str = "train", max_steps: int | None = None):
        assert mode in ("train", "val", "predict"), mode
        self.mode = mode; self.model.train(mode == "train"); self._call("on_start", self)
        try:
            for b in batches:
                if (max_steps is not None and self.step >= max_steps) or self.stop: break
                ctx = Ctx(self, mode, self.step, x=b["x"].to(self.device), y=b["y"].to(self.device) if b.get("y") is not None else None, w=b["w"].to(self.device) if b.get("w") is not None else None, origin=b.get("origin"), meta=b.get("meta", {}))
                self._call("on_batch_start", ctx)
                with torch.set_grad_enabled(mode == "train"): ctx.out = self.forward(self.model, ctx.x)
                self._call("on_after_forward", ctx); self._call("on_after_loss", ctx); self._call("on_batch_end", ctx); self.step += 1
        finally: self._call("on_end", self)
        return self
