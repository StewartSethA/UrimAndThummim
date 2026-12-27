"""Load a window model from a manifest (JSON).  The manifest names a plugin builder "module:function" (module file in the manifest's "path"),
the checkpoint, the window geometry (P, S, D) and a free-form config; the builder returns an object with forward(x), optionally compiled() and side.
x is a raw uint8 window batch (B, 17, P, P) on the card; the output is the ink probability (B, P, P)."""
import hashlib, importlib, inspect, json, os, sys


def _md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


class Model:
    """a plugin's window model behind predict() / compiled() / side"""
    def __init__(self, obj):
        self.obj = obj; self.side = dict(getattr(obj, "side", {}) or {})
    def predict(self, x): return self.obj.forward(x)
    def compiled(self): return Model(self.obj.compiled() if hasattr(self.obj, "compiled") else self.obj)


def load_manifest(manifest, device="cuda"):
    m = json.load(open(manifest)); m.setdefault("_manifest_path", os.path.abspath(manifest))
    for k in ("family", "builder", "window"): assert k in m, f"manifest lacks '{k}'"
    mod, fn = m["builder"].split(":")
    if m.get("path"): sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(m["_manifest_path"]), m["path"])))
    build = getattr(importlib.import_module(mod), fn)
    obj = build(m, device) if len(inspect.signature(build).parameters) >= 2 else build(m)
    mdl = Model(obj)
    mdl.side.update(manifest=m["_manifest_path"], family=m["family"], builder=m["builder"], ckpt=m.get("ckpt"),
                    ckpt_md5=_md5(m["ckpt"]) if m.get("ckpt") and os.path.exists(m["ckpt"]) else None, preprocess=m.get("preprocess"), provenance=m.get("provenance"))
    return m, mdl
