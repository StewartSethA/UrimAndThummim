"""Model-agnostic dynamic-render tile inference core.

Streams along the long axis (columns) of a segment canvas: the input is rendered on the card in column strips by render_stack.ExactRenderer
(17 planes around the mesh), kept in a rolling input buffer of about P + S columns x the canvas height.  Model outputs are blended on the card in
rolling accumulators, converted to uint8 on the card, and only uint8 column strips are copied to the host, into a disk-backed uint8 canvas
(np.memmap) that a separate process encodes as a streaming PNG with a JSON sidecar.  Both faces (raw plane order fwd and rev) are predicted from
one render: rev = the same 17 planes in reversed order.

BlendPipeline: tiles P x P at stride S on villa's sliding-position grid (both axes); a tile is run when any pixel of its mesh plane (plane 8 of 17)
is valid; weight = floored Hann x validity; accumulation in fp32; map = floor(255 clamp(acc / w)).
"""
import os, sys, time, json, math, threading, queue, struct, zlib, subprocess, hashlib
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def sliding(length, patch, stride):
    if length <= patch: return [0]
    pos = list(range(0, length - patch + 1, max(1, stride)))
    if pos[-1] != length - patch: pos.append(length - patch)
    return pos


def hann_floored(P, dev):
    """villa's floored Hann blend map (hann.py)"""
    sys.path.insert(0, HERE); from hann import compute_importance_map_2d
    return compute_importance_map_2d(patch_size=(P, P), mode="hann").to(dev)


# ------------------------------------------------------------------ input sources
class RenderSource:
    """dynamic render"""
    def __init__(self, renderer, rect):
        self.R = renderer; self.y0, self.y1, self.x0, self.x1 = rect; self.H = self.y1 - self.y0; self.W = self.x1 - self.x0; self.NS = renderer.NS
        self.dev = renderer.dev
        self._pf_q = queue.Queue(maxsize=4); self._pf_done = set(); self.pf_files = 0
        threading.Thread(target=self._prefetcher, daemon=True).start()

    def read(self, cx0, cx1):
        """(NS, H, cx1 - cx0) uint8 on the card, local column coords"""
        return self.R.render(self.y0, self.y1, self.x0 + cx0, self.x0 + cx1)

    def prefetch(self, cx0, cx1):
        if cx0 >= self.W or cx1 <= cx0: return
        try:
            keys = self.R.chunk_keys(self.y0, self.y1, self.x0 + cx0, self.x0 + min(cx1, self.W))
            self._pf_q.put_nowait([int(k) for k in keys if int(k) not in self._pf_done and int(k) not in self.R.pool.resident])
        except queue.Full: pass

    def _prefetcher(self):
        """reads the next strip's chunk files into the page cache while the net runs.  Independent of the chunk pool (no shared state), so it cannot change a render."""
        from concurrent.futures import ThreadPoolExecutor
        ex = ThreadPoolExecutor(int(os.environ.get("URIM_PREFETCH_THREADS", 16))); buf = threading.local()
        def rd(p):
            b = getattr(buf, "b", None)
            if b is None: b = buf.b = bytearray(2 << 20)
            try:
                with open(p, "rb", buffering=0) as f:
                    while f.readinto(b): pass
                return 1
            except OSError: return 0
        while True:
            ks = [k for k in self._pf_q.get() if k not in self._pf_done]
            self._pf_done.update(ks)
            self.pf_files += sum(ex.map(rd, [self.R.chunk_path(k) for k in ks]))

    def stats(self):
        return dict(blocks=self.R.blocks, row_splits=self.R.splits, chunks_loaded=self.R.pool.chunks_loaded, gb_read=round(self.R.pool.bytes_read / 2 ** 30, 2),
                    chunks_missing=self.R.pool.n_missing, chunks_short=self.R.pool.n_short, chunks_oserror=self.R.pool.n_oserror, prefetched_files=self.pf_files,
                    timers={k: round(v, 1) for k, v in self.R.timer.report().items()})


class InputRing:
    """rolling buffer of rendered columns [lo, hi) x all rows (padded to Hp rows with zeros)"""
    def __init__(self, src, Hp, cap, step):
        self.src = src; self.Hp = Hp; self.cap = cap; self.step = step; self.lo = 0; self.hi = 0
        self.buf = torch.zeros((src.NS, Hp, cap), dtype=torch.uint8, device=src.dev); self.t_render = 0.0
    def advance(self, a):
        """drop columns left of a (the driver passes the smallest column any pipeline still needs)"""
        if a > self.lo:
            keep = max(0, self.hi - a)
            if keep: self.buf[:, :, :keep] = self.buf[:, :, a - self.lo:self.hi - self.lo].clone()
            self.lo = a; self.hi = max(self.hi, a)
    def get(self, a, b):
        """columns [a, b) (local)"""
        b = min(b, self.src.W)
        if a < self.lo: raise RuntimeError(f"input ring asked for column {a} < {self.lo}")
        if b - self.lo > self.cap: raise RuntimeError(f"input ring capacity {self.cap} < {b - self.lo} columns")
        if b > self.hi:
            nb = min(self.src.W, max(b, self.hi + self.step), self.lo + self.cap)
            t = time.perf_counter(); blk = self.src.read(self.hi, nb); self.t_render += time.perf_counter() - t
            self.buf[:, :self.src.H, self.hi - self.lo:nb - self.lo] = blk; self.hi = nb
            self.src.prefetch(nb, nb + 2 * self.step)
        return self.buf[:, :, a - self.lo:b - self.lo]


# ------------------------------------------------------------------ output canvases
class Canvas:
    """uint8 (H, W) on disk (np.memmap), filled column strip by column strip; running statistics for the blank check"""
    def __init__(self, path, H, W):
        self.path = path; self.H, self.W = H, W
        self.mm = np.memmap(path, dtype=np.uint8, mode="w+", shape=(H, W)); self.n = 0; self.nz = 0; self.sum = 0; self.max = 0; self.cols = 0
        # The file is row-major but strips arrive column by column: a thin strip touches one page in every row, and each 4 KB page holds
        # BLK columns, so writing every strip straight into the memmap rewrites each page BLK / strip-width times (measured:
        # 175 GB written for a 5.4 GB map, and the writers sat in balance_dirty_pages). Strips are therefore collected in RAM blocks of BLK
        # columns and a block goes to the file once, when the sweep has moved past it (sync() writes the rest).
        self.BLK = 4096; self.bufs = {}; self.flushed = set()
    def _block(self, b):
        if b not in self.bufs:
            x = b * self.BLK; w = min(self.BLK, self.W - x)
            self.bufs[b] = np.array(self.mm[:, x:x + w]) if b in self.flushed else np.zeros((self.H, w), np.uint8)
        return self.bufs[b]
    def _write_block(self, b):
        buf = self.bufs.pop(b); x = b * self.BLK
        if b in self.flushed or buf.any(): self.mm[:, x:x + buf.shape[1]] = buf; self.flushed.add(b)
    def sync(self, keep_from=None):
        """write finished blocks to the file (all of them when keep_from is None, else the blocks below keep_from)"""
        for b in sorted(self.bufs):
            if keep_from is None or b < keep_from: self._write_block(b)
    def put(self, x0, strip_u8):
        """strip_u8: uint8 torch tensor (h >= H, w) ON THE CARD; only uint8 crosses to the host"""
        a = strip_u8[:self.H].contiguous().cpu().numpy()
        if a.any():                                                           # an all-zero strip is not written: the file stays sparse (wide spans are mostly blank where the CT is absent)
            x, x1 = x0, x0 + a.shape[1]
            while x < x1:
                b = x // self.BLK; e = min(x1, (b + 1) * self.BLK); self._block(b)[:, x - b * self.BLK:e - b * self.BLK] = a[:, x - x0:e - x0]; x = e
            self.sync(keep_from=max(0, x0 // self.BLK - 1))
        self.n += a.size; self.nz += int(np.count_nonzero(a)); self.sum += int(a.sum(dtype=np.int64)); self.max = max(self.max, int(a.max()) if a.size else 0); self.cols = max(self.cols, x0 + a.shape[1])
    def stats(self):
        return dict(px=self.n, nonzero_px=self.nz, nonzero_frac=round(self.nz / max(1, self.n), 5), mean_u8=round(self.sum / max(1, self.n), 3),
                    mean_u8_over_nonzero=round(self.sum / max(1, self.nz), 3), max_u8=self.max, columns_written=self.cols)


def write_png_stream(u8_path, H, W, png_path, rows=256, level=1):
    """streaming grey PNG encoder over a uint8 memmap (filter 0, one zlib stream, IDAT chunks); never holds the image"""
    mm = np.memmap(u8_path, dtype=np.uint8, mode="r", shape=(H, W)); tmp = png_path + ".tmp"
    def chunk(f, typ, data): f.write(struct.pack(">I", len(data))); f.write(typ); f.write(data); f.write(struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF))
    with open(tmp, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n"); chunk(f, b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 0, 0, 0, 0)); co = zlib.compressobj(level)
        buf = np.zeros((rows, W + 1), np.uint8)
        for r0 in range(0, H, rows):
            r1 = min(H, r0 + rows); b = buf[:r1 - r0]; b[:, 0] = 0; b[:, 1:] = mm[r0:r1]; d = co.compress(b.tobytes())
            if d: chunk(f, b"IDAT", d)
        d = co.flush()
        if d: chunk(f, b"IDAT", d)
        chunk(f, b"IEND", b"")
    os.replace(tmp, png_path)


def encode_map(job):
    """runs in a separate process (python ink_core.py encode JOB.json): PNG from the memmap, then a JSON sidecar; final maps drop the memmap"""
    t0 = time.time(); write_png_stream(job["u8"], job["H"], job["W"], job["png"])
    meta = dict(job["meta"]); meta["png_md5"] = hashlib.md5(open(job["png"], "rb").read()).hexdigest() if os.path.getsize(job["png"]) < 4e9 else None
    meta["encode_s"] = round(time.time() - t0); meta.update(canvas=job.get("canvas"), rect_origin=job.get("rect_origin"))
    json.dump(meta, open(job["png"][:-4] + ".json", "w"), indent=1)
    if job.get("final") and job.get("drop_u8") and os.path.exists(job["png"]): os.remove(job["u8"])
    print("ENCODED", job["family"], job["png"], f"{time.time() - t0:.0f}s", flush=True)


class Publisher:
    def __init__(self, seg, canvas=None, rect_origin=(0, 0)):
        self.seg, self.canvas, self.rect_origin = seg, canvas, rect_origin; self.procs = []; self.busy = {}
    def submit(self, cv, png, family, meta, final, drop_u8=None):
        if not final and self.busy.get(family) is not None and self.busy[family].poll() is None: return False      # previous snapshot of this map still encoding: skip this one
        cv.sync(); cv.mm.flush()
        job = dict(u8=cv.path, H=cv.H, W=cv.W, png=png, family=family, seg=self.seg, canvas=self.canvas, rect_origin=self.rect_origin, meta=meta, final=final, drop_u8=final if drop_u8 is None else drop_u8)
        jf = png[:-4] + ".job.json"; json.dump(job, open(jf, "w"))
        lf = open(png[:-4] + ".encode.log", "a")
        p = subprocess.Popen(["nice", "-n", "5", sys.executable, os.path.abspath(__file__), "encode", jf], stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ), start_new_session=True)      # survives the inference processob while maps encode
        self.procs.append((family, p)); self.busy[family] = p; return True
    def wait(self, hb=None):
        for fam, p in self.procs:
            while p.poll() is None:
                time.sleep(5)
                if hb: hb(f"waiting for encoder of {fam}")
        bad = [(f, p.returncode) for f, p in self.procs if p.returncode != 0]
        return bad


# ------------------------------------------------------------------ pipelines
class BlendPipeline:
    """one tiled, Hann-blended model over the canvas; one output per face"""
    def __init__(self, name, P, S, predict, faces, Hp, W, H, dev, batch, quant="floor"):
        self.quant = quant; self.name, self.P, self.S, self.predict, self.faces, self.batch = name, P, S, predict, faces, batch
        self.H, self.W, self.Hp = H, W, Hp; self.dev = dev
        self.ys = sliding(max(H, P), P, S); self.xs = sliding(max(W, P), P, S); self.k = 0
        self.wmap = hann_floored(P, dev); self.cap = P + S
        self.acc = {f: torch.zeros((Hp, self.cap), device=dev) for f in faces}; self.wac = torch.zeros((Hp, self.cap), device=dev); self.a0 = 0
        self.tiles = 0; self.t_net = 0.0
    def done(self): return self.k >= len(self.xs)
    def lo_need(self): return self.xs[self.k] if self.k < len(self.xs) else self.W
    def column_batches(self, ring):
        x = self.xs[self.k]; P = self.P; blk = ring.get(x, x + P)               # (NS, Hp, P)
        if blk.shape[2] < P: blk = torch.nn.functional.pad(blk, (0, P - blk.shape[2]))
        mid = blk[blk.shape[0] // 2] > 0                                          # mesh plane (8 of 17)
        sel = [y for y in self.ys if bool(mid[y:y + P].any())]
        off = x - self.a0
        for b0 in range(0, len(sel), self.batch):
            yy = sel[b0:b0 + self.batch]
            raw = torch.stack([blk[:, y:y + P] for y in yy])                      # (B, NS, P, P) uint8 on the card
            vm = torch.stack([mid[y:y + P].float() for y in yy])
            for fi, f in enumerate(self.faces):
                yield dict(x=raw if f == "fwd" else raw.flip(1), meta=dict(face=f, yy=yy, vm=vm, off=off, last_face=fi == len(self.faces) - 1))
    def accumulate(self, f, yy, pr, vm, off, last_face):
        P = self.P
        for j, y in enumerate(yy): self.acc[f][y:y + P, off:off + P] += pr[j] * (self.wmap * vm[j])
        if last_face:
            for j, y in enumerate(yy): self.wac[y:y + P, off:off + P] += self.wmap * vm[j]
            self.tiles += len(yy)
    def step(self, ring, emit):
        x = self.xs[self.k]
        for b in self.column_batches(ring):
            t = time.perf_counter(); m = b["meta"]; pr = self.predict(b["x"]); self.accumulate(m["face"], m["yy"], pr, m["vm"], m["off"], m["last_face"]); self.t_net += time.perf_counter() - t
        self.close_column(emit)
        return x
    def close_column(self, emit):
        nx = self.xs[self.k + 1] if self.k + 1 < len(self.xs) else self.W
        n = nx - self.a0
        if n > 0:
            w_ = self.wac[:, :n]
            for f in self.faces:
                o = torch.where(w_ > 0, self.acc[f][:, :n] / w_.clamp(min=1e-12), torch.zeros_like(w_))
                q = (o.clamp(0, 1) * 255); q = q.floor() if self.quant == "floor" else q.round()
                emit(self.name, f, self.a0, q.to(torch.uint8))
                keep = self.cap - n; self.acc[f][:, :keep] = self.acc[f][:, n:].clone(); self.acc[f][:, keep:] = 0
            keep = self.cap - n; self.wac[:, :keep] = self.wac[:, n:].clone(); self.wac[:, keep:] = 0
            self.a0 = nx
        self.k += 1


def gpu_mem():
    return round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "encode":
    encode_map(json.load(open(sys.argv[2])))
