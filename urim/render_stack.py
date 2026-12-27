"""EXACT block renderer for dynamic-render inference.

Renders any column block [x0, x1) x rows [y0, y1) of a flat tifxyz surface + uncompressed 128^3 CT zarr straight into a
(NS, h, w) uint8 tensor ON THE CARD, with pixel values identical to the whole-canvas band render of
gpu_render/render_gpu.py (render(rect=None), band_h 128, no pool-forced band split):
  * rows: every 128-row band aligned at canvas row 0 gets the band origin oy exactly as render() computes it (v0 + y0 in
    float32, then j local in the band), so rows are those of the whole-canvas render;
  * columns: a copy of the gen_band kernel with one extra int argument `xoff` computes fx = fma(i + xoff + 4, sxw, ox) with
    ox of the FULL canvas row (rx0 = 0), i.e. the global column index, so columns are those of the whole-canvas render
    (render(rect=...) instead shifts the float32 origin by rx0: 0.03-0.7 % of pixels differ by 1 grey level, so it is not used for inference).
  * planes: only the NS planes asked for (17 = planes 24..40 of the 65-plane render: the offsets (zi - 8) * step equal
    (zi + 24 - 32) * step exactly in float32), so memory and work are 17/65 of the old render.
Kernels: mark_chunks / sample_band / build_normals are the unmodified ones of kernels.cu; the chunk pool is render_gpu's
ChunkPool (never evicts a chunk the block needs; a block whose chunks do not fit is split into 128-aligned row halves,
which keeps it exact).  Missing chunk files are counted (pool.n_missing) and announced by the caller.
"""
import ctypes, os, re, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for _gp in (os.path.join(HERE, "gpu_render"),):
    sys.path.insert(0, os.path.abspath(_gp))
import render_gpu as RG                       # noqa: E402
from cuda_rt import Module                    # noqa: E402

BAND = 128


def _kernel_src():
    src = open(os.path.join(HERE, "gpu_render", "kernels.cu")).read()
    m = re.search(r'extern "C" __global__ void gen_band\((.*?)\n}\n', src, re.S)
    g = m.group(0)
    g2 = g.replace("void gen_band(", "void gen_band_xoff(").replace("int W, int H,", "int W, int H, int xoff,", 1)
    g2 = g2.replace("(float)(i + 4)", "(float)(i + xoff + 4)")
    assert g2.count("i + xoff + 4") == 2, "gen_band layout changed: (float)(i + 4) must appear twice (FMA and non-FMA branch)"
    return src + "\n" + g2


class ExactRenderer:
    def __init__(self, seg_dir, vol_path, tgt_scale, num_slices=17, slice_step=1.0, device=0, pool_gb=3.0, io_threads=8):
        torch.cuda.set_device(device)
        self.dev = torch.device(f"cuda:{device}")
        self.mod = Module("#define STEP_FMA 1\n#define WARP_FMA 1\n#define NORM_FMA 1\n" + _kernel_src(), device=device)
        self.vol = RG.ZarrU8(vol_path, 0)
        nslots = max(64, int(pool_gb * 2 ** 30 // RG.CHUNK_VOX))
        self.pool = RG.ChunkPool(self.vol, nslots, str(self.dev), io_threads=io_threads)
        self.timer = RG.Timer()
        pts, scale = RG.load_surface(seg_dir)
        self.srows, self.scols, _ = pts.shape
        vmask = RG.valid_mask(pts)
        self.scale = scale
        f32 = np.float32
        self.render_scale = float(tgt_scale) * (1.0 * 1.0 * float(f32(1.0)))
        sxr = self.render_scale / float(scale[0]); syr = self.render_scale / float(scale[1])
        self.W = max(1, int(round(self.scols * sxr))); self.H = max(1, int(round(self.srows * syr)))
        self.NS = int(num_slices)
        center = 0.5 * (max(1, self.NS) - 1.0)
        offs = np.array([np.float32((zi - center + 0.0) * slice_step) for zi in range(self.NS)], dtype=np.float32)
        self.d_off = torch.from_numpy(offs).to(self.dev)
        self.d_pts = torch.from_numpy(np.ascontiguousarray(pts)).to(self.dev)
        self.d_val = torch.from_numpy(np.ascontiguousarray(vmask)).to(self.dev)
        self.d_nc = torch.empty(self.srows * self.scols * 3, dtype=torch.float32, device=self.dev)
        self.mod.launch("build_normals", ((self.srows * self.scols + 255) // 256,), (256,),
                        [self.d_pts, ctypes.c_int(self.srows), ctypes.c_int(self.scols), self.d_nc])
        torch.cuda.synchronize()
        self.center_x = f32(float(self.scols) / 2.0 / float(scale[0]))
        self.center_y = f32(float(self.srows) / 2.0 / float(scale[1]))
        self.sxw = float(scale[0]) / float(self.render_scale)
        self.syw = float(scale[1]) / float(self.render_scale)
        u0 = f32(f32(-0.5) * f32(self.W - f32(1.0)))                       # rx0 = 0: the whole-canvas row origin
        ul_x = f32(f32(f32(u0) / f32(self.render_scale)) + self.center_x) * scale[0]
        self.ox = float(ul_x) - 4.0 * self.sxw
        self.grid_valid = vmask                                             # surface grid validity (for coarse skipping)
        self.bufs = {}
        self.blocks = 0; self.splits = 0

    def oy(self, y0):
        f32 = np.float32
        v0 = f32(f32(-0.5) * f32(self.H - f32(1.0))); v0 = f32(v0 + f32(y0))
        ul_y = f32(f32(f32(v0) / f32(self.render_scale)) + self.center_y) * self.scale[1]
        return float(ul_y) - 4.0 * self.syw

    def _buf(self, name, n, dtype):
        b = self.bufs.get(name)
        if b is None or b.numel() < n:
            b = torch.empty(int(n * 1.25) + 1024, dtype=dtype, device=self.dev); self.bufs[name] = b
        return b[:n]

    def render(self, y0, y1, x0, x1, out=None):
        """(NS, y1 - y0, x1 - x0) uint8 on the card.  y0 must be a multiple of 128 (exactness of the row origins)."""
        assert y0 % BAND == 0, "y0 must be 128-aligned"
        y1 = min(y1, self.H); x1 = min(x1, self.W); h, w = y1 - y0, x1 - x0
        if h <= 0 or w <= 0: raise ValueError(f"empty block rows {y0}-{y1} cols {x0}-{x1}")
        if out is None: out = torch.empty((self.NS, h, w), dtype=torch.uint8, device=self.dev)
        work = [(y0, y1)]
        while work:
            a, b = work.pop()
            try:
                self._render_rows(a, b, x0, x1, out[:, a - y0:b - y0])
            except RG.PoolTooSmall:
                n = (b - a + BAND - 1) // BAND
                if n <= 1:
                    if (x1 - x0) <= 16: raise
                    raise RuntimeError(f"one 128-row band of {x1 - x0} columns needs more chunks than the pool holds: raise --pool-gb")
                m = a + (n // 2) * BAND; work.append((m, b)); work.append((a, m)); self.splits += 1
        self.blocks += 1
        return out

    def _render_rows(self, a, b, x0, x1, out_view):
        h, w = b - a, x1 - x0; n = h * w
        base = self._buf("base", n * 3, torch.float32); dirs = self._buf("dirs", n * 3, torch.float32)
        st = torch.cuda.current_stream().cuda_stream
        t0 = time.perf_counter()
        for yb in range(a, b, BAND):                                        # one launch per 128-aligned band: its own origin, rows local
            dh = min(BAND, b - yb); off = (yb - a) * w * 3; npx = dh * w
            self.mod.launch("gen_band_xoff", ((npx + 255) // 256,), (256,), [
                self.d_pts, self.d_val, self.d_nc, ctypes.c_int(self.srows), ctypes.c_int(self.scols),
                ctypes.c_float(self.ox), ctypes.c_float(self.oy(yb)), ctypes.c_float(self.sxw), ctypes.c_float(self.syw),
                ctypes.c_int(w), ctypes.c_int(dh), ctypes.c_int(x0), ctypes.c_float(1.0), ctypes.c_float(1.0),
                base[off:], dirs[off:]], stream=st)
        SZ, SY, SX = self.vol.shape; CNZ, CNY, CNX = self.vol.cn
        self.pool.marks.zero_()
        self.mod.launch("mark_chunks", ((n + 255) // 256,), (256,), [base, dirs, self.d_off, ctypes.c_int(self.NS), ctypes.c_int(w), ctypes.c_int(h),
                        ctypes.c_int(SZ), ctypes.c_int(SY), ctypes.c_int(SX), ctypes.c_int(CNZ), ctypes.c_int(CNY), ctypes.c_int(CNX), self.pool.marks], stream=st)
        keys = torch.nonzero(self.pool.marks, as_tuple=False).flatten().cpu().numpy()
        self.timer.add("gen_mark", time.perf_counter() - t0); t1 = time.perf_counter()
        self.pool.band_base += 1
        self.pool.ensure(keys.tolist(), self.pool.band_base, self.timer)
        self.timer.add("ensure", time.perf_counter() - t1); t2 = time.perf_counter()
        tmp = self._buf("sample", self.NS * n, torch.uint8)
        self.mod.launch("sample_band", ((n + 255) // 256,), (256,), [base, dirs, self.d_off, ctypes.c_int(self.NS), ctypes.c_int(w), ctypes.c_int(h),
                        ctypes.c_int(SZ), ctypes.c_int(SY), ctypes.c_int(SX), ctypes.c_int(CNY), ctypes.c_int(CNX), self.pool.lut, self.pool.pool, tmp], stream=st)
        out_view.copy_(tmp.view(self.NS, h, w))
        self.timer.add("sample", time.perf_counter() - t2)

    def chunk_keys(self, y0, y1, x0, x1):
        """chunk keys a block will need (for prefetch); same gen + mark as render()"""
        h, w = min(y1, self.H) - y0, min(x1, self.W) - x0; n = h * w
        if h <= 0 or w <= 0: return np.zeros(0, np.int64)
        base = self._buf("pbase", n * 3, torch.float32); dirs = self._buf("pdirs", n * 3, torch.float32)
        marks = self._buf("pmarks", self.pool.marks.numel(), torch.uint8); marks.zero_()
        st = torch.cuda.current_stream().cuda_stream
        for yb in range(y0, y0 + h, BAND):
            dh = min(BAND, y0 + h - yb); off = (yb - y0) * w * 3; npx = dh * w
            self.mod.launch("gen_band_xoff", ((npx + 255) // 256,), (256,), [
                self.d_pts, self.d_val, self.d_nc, ctypes.c_int(self.srows), ctypes.c_int(self.scols),
                ctypes.c_float(self.ox), ctypes.c_float(self.oy(yb)), ctypes.c_float(self.sxw), ctypes.c_float(self.syw),
                ctypes.c_int(w), ctypes.c_int(dh), ctypes.c_int(x0), ctypes.c_float(1.0), ctypes.c_float(1.0),
                base[off:], dirs[off:]], stream=st)
        SZ, SY, SX = self.vol.shape; CNZ, CNY, CNX = self.vol.cn
        self.mod.launch("mark_chunks", ((n + 255) // 256,), (256,), [base, dirs, self.d_off, ctypes.c_int(self.NS), ctypes.c_int(w), ctypes.c_int(h),
                        ctypes.c_int(SZ), ctypes.c_int(SY), ctypes.c_int(SX), ctypes.c_int(CNZ), ctypes.c_int(CNY), ctypes.c_int(CNX), marks], stream=st)
        return torch.nonzero(marks, as_tuple=False).flatten().cpu().numpy()

    def chunk_path(self, key):
        cnz, cny, cnx = self.vol.cn
        return self.vol.chunk_path(key // (cnx * cny), (key // cnx) % cny, key % cnx)

    def valid_cols(self):
        """per canvas column: does any surface grid cell map there (coarse, dilated by 2 grid cells; for skipping empty columns)"""
        colv = self.grid_valid.any(0)
        k = np.ones(5, bool); colv = np.convolve(colv.astype(np.uint8), k.astype(np.uint8), mode="same") > 0
        xs = np.clip(((np.arange(self.W) + 0.5) * self.sxw).astype(np.int64), 0, self.scols - 1)
        return colv[xs]
