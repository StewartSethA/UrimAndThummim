#!/usr/bin/env python3
"""Dynamic-render ink inference of one window model (manifest) over a rectangle of a flattened segment canvas.

usage: ink_infer.py --manifest M --seg FLATDIR --vol ZARR --scale S --faces rev --batch 8 --rect y0 y1 x0 x1 --out DIR
                    [--S stride] [--name NAME] [--compile auto|on|off] [--pool-gb 3] [--io-threads 4]
The input stack (17 planes, one voxel apart along the surface normal, centred on the mesh) is rendered on the GPU straight from the CT zarr
and the tifxyz mesh (no pre-rendered layers); P x P windows at stride S are run when their centre plane touches the mesh; outputs are blended
with a floored Hann window weighted by mesh validity, in fp32, and written as floor(255 p) uint8.  Faces: fwd = raw plane order, rev = the
17 planes reversed (both from one render); the rev map gets the suffix _rev.
Output in --out: <name>[_rev].png (rect-sized uint8 map) + .json sidecar (checkpoint md5, window, scale, rect, canvas, tiles, timings), run.log."""
import argparse, json, os, sys, time, hashlib, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True, help="window model manifest (builder module:function, ckpt, window P/S/D, config)")
ap.add_argument("--seg", required=True, help="flat tifxyz dir (x/y/z.tif + meta.json)"); ap.add_argument("--vol", required=True, help="uncompressed 128^3 CT zarr")
ap.add_argument("--scale", type=float, required=True, help="render scale (canvas px per CT voxel)")
ap.add_argument("--slice-step", type=float, default=1.0); ap.add_argument("--faces", default="fwd,rev")
ap.add_argument("--P", type=int, default=None, help="tile px (default: the manifest's)"); ap.add_argument("--S", type=int, default=None, help="tile stride px (default: the manifest's)")
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--compile", default="auto", choices=["auto", "on", "off"]); ap.add_argument("--bench-batches", type=int, default=8)
ap.add_argument("--name", default=None, help="map name (default: the manifest's family)"); ap.add_argument("--seg-name", default=None, help="segment name recorded in the sidecar")
ap.add_argument("--rect", type=int, nargs=4, default=None, metavar=("Y0", "Y1", "X0", "X1")); ap.add_argument("--out", required=True)
ap.add_argument("--pool-gb", type=float, default=3.0); ap.add_argument("--io-threads", type=int, default=8)
ap.add_argument("--quant", default="floor", choices=["floor", "round"], help="uint8 quantisation of the blended probability (floor(255 p) was used)")
ap.add_argument("--cudnn-benchmark", type=int, default=1, help="1 = let cuDNN pick the fastest algorithms (as used)")
ap.add_argument("--keep-u8", action="store_true", help="keep the raw uint8 canvas file next to the PNG")
ap.add_argument("--deterministic", action="store_true", help="bit-reproducible runs: cuDNN autotuning off, deterministic cuDNN / torch algorithms (slower; the submitted maps were made WITHOUT it, with autotuning on)")
a = ap.parse_args()
import numpy as np, torch
import ink_core as DC
dev = torch.device("cuda"); torch.backends.cudnn.benchmark = bool(a.cudnn_benchmark)
if a.deterministic:                                                      # same algorithm on every run: cuDNN autotuning picks kernels by timing, which made two identical runs differ by +-1 grey level on ~0.05 % of pixels
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8"); torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True; torch.use_deterministic_algorithms(True)
faces = [f for f in a.faces.split(",") if f]; assert set(faces) <= {"fwd", "rev"}
os.makedirs(a.out, exist_ok=True)
T0 = time.time(); LOG = open(os.path.join(a.out, "run.log"), "a")
def log(*s):
    m = time.strftime("%FT%T ") + " ".join(str(x) for x in s); print(m, flush=True); LOG.write(m + "\n"); LOG.flush()
MJ = json.load(open(a.manifest)); a.ckpt = MJ.get("ckpt") or a.manifest; a.name = a.name or MJ["family"]
md5 = hashlib.md5(open(a.ckpt, "rb").read()).hexdigest()
log("START", " ".join(sys.argv), "ckpt md5", md5)

# ------------------------------------------------------------------ source
import render_stack as DR
R = DR.ExactRenderer(a.seg, a.vol, a.scale, num_slices=17, slice_step=a.slice_step, device=0, pool_gb=a.pool_gb, io_threads=a.io_threads)
Hf, Wf = R.H, R.W; rect = tuple(a.rect) if a.rect else (0, Hf, 0, Wf)
src = DC.RenderSource(R, rect); um = json.load(open(os.path.join(a.vol, "meta.json")))["voxelsize"] / a.scale
H, W = src.H, src.W
log(f"canvas {Hf}x{Wf}, region rows {rect[0]}-{rect[1]} cols {rect[2]}-{rect[3]} = {H}x{W}, {um} um/px, faces {faces}")

# ------------------------------------------------------------------ model
COMPILE = {}
def bench(name, fn_eager, fn_comp, sample):
    """time eager vs torch.compile on the run's own batch shape (warm-up excluded); return the faster (or the compiled one with --compile on)"""
    if a.compile == "off": COMPILE[name] = dict(choice="eager", reason="--compile off"); return fn_eager
    def tm(fn, n):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n): fn(sample)
        torch.cuda.synchronize(); return (time.perf_counter() - t) / n
    with torch.inference_mode():
        fn_eager(sample); te = tm(fn_eager, a.bench_batches)
        tc0 = time.perf_counter()
        try:
            fn_comp(sample); fn_comp(sample); tcomp = time.perf_counter() - tc0; tc = tm(fn_comp, a.bench_batches)
        except Exception as e:
            COMPILE[name] = dict(choice="eager", eager_s_per_batch=round(te, 4), compile_error=repr(e)[:300]); log("COMPILE FAILED", name, repr(e)[:300]); return fn_eager
    choice = "compiled" if (a.compile == "on" or tc < te) else "eager"
    COMPILE[name] = dict(choice=choice, eager_s_per_batch=round(te, 4), compiled_s_per_batch=round(tc, 4), compile_warmup_s=round(tcomp, 1), batch_shape=list(sample.shape), batches=a.bench_batches)
    log("COMPILE BENCH", name, json.dumps(COMPILE[name])); return fn_comp if choice == "compiled" else fn_eager

def pad_batch(fn, B):
    """fixed batch shape (no recompiles): pad with zeros, drop the padding"""
    def g(x):
        n = x.shape[0]
        if n < B: x = torch.cat([x, torch.zeros((B - n,) + tuple(x.shape[1:]), dtype=x.dtype, device=x.device)])
        return fn(x)[:n]
    return g

PIPE = []; SIDE = dict(model="manifest", ckpt=a.ckpt, ckpt_md5=md5, scale=a.scale, um_per_px=round(um, 4), slice_step=a.slice_step, planes="17 (offsets -8..+8 voxels along the surface normal)",
                       render="render_stack.ExactRenderer (17 planes)", rect=list(rect), canvas=[Hf, Wf], script="urim/ink_infer.py")
Hp = max(H, a.P or 0, 768)
import model_loader as API
MAN, MDL = API.load_manifest(a.manifest, "cuda"); a.P = a.P or MAN["window"].get("P"); a.S = a.S or MAN["window"].get("S"); SIDE["window_from_manifest"] = MAN["window"]
assert a.P and a.S, "--P and --S are required (or stated in the manifest)"
core = MDL.predict; _cm = []
def core_c(x):
    if not _cm: _cm.append(MDL.compiled())
    return _cm[0].predict(x)
SIDE.update(MDL.side)
SIDE.update(P=a.P, S=a.S, blend=f"floored hann x mesh-plane validity, fp32 accumulation, {a.quant}(255 p)", batch=a.batch)
fam = {"main": a.name}
pipe = DC.BlendPipeline("main", a.P, a.S, None, faces, Hp, W, H, dev, a.batch, quant=a.quant); PIPE.append(pipe); CAP = a.P + a.S + 64; STEP = a.S
def make_predict(sample):
    f = bench("manifest", pad_batch(core, a.batch), pad_batch(core_c, a.batch), sample); pipe.predict = lambda x: f(x)
PRED_INIT = make_predict

# ------------------------------------------------------------------ canvases + writer
pub = DC.Publisher(a.seg_name or os.path.basename(os.path.normpath(a.seg)), canvas=(Hf, Wf) if (rect != (0, Hf, 0, Wf)) else None, rect_origin=(rect[0], rect[2]))
CV = {}
for key, fbase in fam.items():
    for f in faces:
        fn = fbase + ("_rev" if f == "rev" else "")
        CV[(key, f)] = (DC.Canvas(os.path.join(a.out, f"{fn}.u8"), H, W), fn)
def emit(key, f, x0, strip): CV[(key, f)][0].put(x0, strip)
ring = DC.InputRing(src, Hp, CAP, STEP)
pending_init = True; t_last = time.time()
def meta_for(key, f):
    cv, fn = CV[(key, f)]
    return dict(SIDE, family=fn, face=f, plane_order="raw_rev" if f == "rev" else "raw_fwd", output=key, wall_s=round(time.time() - T0), compile=COMPILE, map_stats=cv.stats(), tiles=getattr(PIPE[0], "tiles", None),
                render_stats=src.stats(), gpu_mem_peak_gb=DC.gpu_mem(), host_rss_peak_gb=round(__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss / 2**20, 2))
def heartbeat(extra=""):
    p = PIPE[0]; el = time.time() - T0; col = min(W, p.lo_need()); fr = col / max(1, W)
    tiles = getattr(p, "tiles", 0); tps = tiles / max(1e-6, el - T_LOOP0) if T_LOOP0 else 0
    log(f"hb col {col}/{W} ({100 * fr:.1f}%) tiles {tiles} ({tps:.2f}/s) elapsed {el:.0f}s eta {(el - T_LOOP0) / max(fr, 1e-6) - (el - T_LOOP0):.0f}s "
        f"gpu_mem_peak {DC.gpu_mem()}GB net {p.t_net:.0f}s render {ring.t_render:.0f}s missing_chunks {src.stats().get('chunks_missing')} {extra}")
T_LOOP0 = 0
def _init(p):
    """the first column runs the eager/compile benchmark on a real batch"""
    global pending_init, T_LOOP0
    if pending_init:
        blk = ring.get(p.lo_need(), p.lo_need() + a.P); mid = blk[8] > 0; ys = [y for y in p.ys if bool(mid[y:y + a.P].any())] or p.ys[:1]
        sample = torch.stack([blk[:, ys[i % len(ys)]:ys[i % len(ys)] + a.P] for i in range(a.batch)])
        if sample.shape[-1] < a.P: sample = torch.nn.functional.pad(sample, (0, a.P - sample.shape[-1]))
        PRED_INIT(sample)
        pending_init = False; T_LOOP0 = time.time() - T0; log("compile/bench done, streaming")
def _ticks():
    global t_last
    if time.time() - t_last > 20: t_last = time.time(); heartbeat()
from loop import Loop as _Loop, Callback as _Cb                              # predict loop: dataloader = the column tiles, forward = the model, accumulation = a callback
_P0 = PIPE[0]
def _batches():
    while not _P0.done():
        ring.advance(_P0.lo_need()); _init(_P0)
        yield from _P0.column_batches(ring)
        _P0.close_column(emit); _ticks()
class _Blend(_Cb):
    def on_batch_start(self, ctx): self.t = time.perf_counter()
    def on_batch_end(self, ctx):
        m = ctx.meta; _P0.accumulate(m["face"], m["yy"], ctx.out, m["vm"], m["off"], m["last_face"]); _P0.t_net += time.perf_counter() - self.t
with torch.inference_mode(): _Loop(torch.nn.Identity(), [_Blend()], device=dev, forward=lambda _m, x: _P0.predict(x)).run(_batches(), "predict")
heartbeat("STREAM DONE")
torch.cuda.synchronize()
for (key, f), (cv, fn) in CV.items():
    m = meta_for(key, f)
    blank = m["map_stats"]["nonzero_frac"] < 1e-4 or m["map_stats"]["max_u8"] == 0
    log("MAP", fn, json.dumps(m["map_stats"]), "BLANK!" if blank else "")
    pub.submit(cv, os.path.join(a.out, f"{fn}.png"), fn, m, final=True, drop_u8=not a.keep_u8)
bad = pub.wait()
log("DONE" if not bad else f"DONE WITH WRITE FAILURES {bad}", f"wall {time.time() - T0:.0f}s tiles {getattr(PIPE[0], 'tiles', None)} render", json.dumps(src.stats()), "compile", json.dumps(COMPILE))
