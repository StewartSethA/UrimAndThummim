# PHerc0125: First Letters

## At a glance

| | |
|---|---|
| Scroll | PHerc0125 |
| Scan | `20250821151825-9.362um-113keV` (Vesuvius Challenge open data) |
| Segment | `PHerc0125_full_w068-096` |
| Box | canvas rows 8832-14080, columns 57800-65900: 49.9 x 76.9 mm, 38.4 cm² |
| Models | Priyank Aranke's Studio soft-loss model, stock reader_v3 |
| Author | Seth Stewart |

## The image

![Detected ink over the rendered segment](images/ink_fire_over_ct__bbox_r8832_c57800.jpg)

The final ink map (Fire colour scale) over the CT surface of the box, turned 180 degrees for reading. 8,100 x 5,248 px at 9.4997 um per pixel.

## How it was made

We read ink on PHerc0125 from segment `PHerc0125_full_w068-096`, windings 68-96 of one spiral fitted to the whole scroll height and flattened into a tifxyz mesh with the lasagna solver. I built a memory-optimized version of the spiral fitter ([villa PR #2588](https://github.com/ScrollPrize/villa/pull/2588)) so that whole-height fits run on older GPUs with 32 GB of VRAM or less. Cheaper models, including the public reader_v3, first screened the segment for ink. Priyank Aranke's published Studio soft-loss model, never trained on PHerc0125, then ran over the whole segment, and I chose the most promising area by eye: canvas rows 8832-14080, columns 57800-65900. On that area I ran Priyank's model at stride 32 with a 4-rotation average and combined the result with the stock reader_v3 map of the same area by a pixel-wise maximum, after stretching each map to its own 1st-99.5th percentile range. The image shows that map over the CT surface, turned 180 degrees for reading.

| Step | Script |
|---|---|
| 1. Priyank's model on the box: 128 px windows, stride 32, 4-rotation average, four column strips | `urim/ink_infer.py` |
| 2. Strips joined with a linear ramp over the 128 px overlaps | `urim/stitch_strips.py` |
| 3. Percentile-stretched pixel-wise maximum with the reader_v3 map | `urim/consensus.py` |
| 4. The image, turned 180 degrees | `urim/make_image.py` |

More detail: [METHOD.md](METHOD.md).

## Checks

- **Image:** re-rendered from the CT, the mesh and the submitted ink map, it is byte-identical to the submitted image.
- **Model re-run:** a full re-run of Priyank's model reproduces the submitted ink map on all but 0.022 % of its pixels, which differ by at most 2 grey levels.
- **Rotation average:** on Priyank's PHerc0841 holdout (53 labelled patches), the 4-rotation average scores AP 0.7673 against 0.7536 without it.
- **Negative control:** the opposite (crusted) face, run the same way on a 2.8 Mpx patch of this segment, has 2.5 % of pixels >= 128, against 20.3 % on the inked face.
- **Models:** the final map uses only public models, and neither lists PHerc0125 in its training data.

## Reproduce it

```bash
git clone https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt third_party/vesuvius-studio-multiscroll-cpt
git -C third_party/vesuvius-studio-multiscroll-cpt checkout 235e3be8a06749344862c89a1e52c81d90b15e0e
mkdir -p weights   # put studio-softloss-20261023-ema.safetensors here (see Models and data)
uv venv --python 3.14 && uv pip install -r requirements.txt && source .venv/bin/activate
VOL=/data/PHerc0125.zarr MESH=/data/PHerc0125_full_w068-096 GPU=0 OUT=out bash reproduce.sh
```

`reproduce.sh` runs steps 1-4 and then `verify/verify.py`, which compares each output with the submission pixel by pixel.

Hardware: a 24 GB GPU or larger. The submission used a V100 32 GB with PyTorch 2.13.0+cu126, and each of the four strips took 18-40 minutes.

## Models and data

Outside inputs, not included in this repository:
- **CT scan:** `20250821151825-9.362um-113keV`, level 0, as a local zarr with 128³ chunks.
- **Mesh:** `PHerc0125_full_w068-096` (tifxyz) from the submission package. MD5 of x / y / z / meta: `ff93a811…`, `358be20f…`, `1dfa726c…`, `d8f56447…`.
- **Priyank Aranke's Studio soft-loss weights:** [release `studio-softloss-20261023`](https://github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), `studio-softloss-20261023-ema.safetensors`, SHA-256 `96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90`, CC BY-NC 4.0.
- **Priyank's model code:** the same repository, commit `235e3be8`, MIT.
- **reader_v3:** [DomRusso2/reader-v3](https://github.com/DomRusso2/reader-v3). The source of the shipped map `data/reader_v3_stock_P384_rev__bbox_r8832_c57800__upright.png` (window 384, stride 192).

No model weights or training data of ours are published.

## Repository layout

```
reproduce.sh                 steps 1-4, then the pixel check
configs/                     model manifest
urim/                        ink inference, stitching, consensus, image, Fire colour scale
data/                        reader_v3 map of the box (upright)
images/                      the image above and the two ink maps in the Fire scale
verify/                      expected pixel hashes, submitted ink map (upright), checker
METHOD.md  LICENSE  LICENSE-DATA  NOTICE
```

## Licence, credits and citation

- **Code:** MIT ([LICENSE](LICENSE)). `urim/hann.py` comes from ScrollPrize/villa (MIT, [NOTICE](NOTICE)).
- **Images, maps and data** (`images/`, `data/`, `verify/*.png`): derived from Vesuvius Challenge data; CC BY-NC 4.0, subject to the Vesuvius Challenge data terms ([LICENSE-DATA](LICENSE-DATA)).
- **Credits:** Priyank Aranke (Studio soft-loss model); domenicor046 (reader_v3 and Reader v2); ScrollPrize/villa; Vesuvius Challenge (scan and tools).

```bibtex
@misc{stewart2026pherc0125,
  author = {Stewart, Seth},
  title  = {PHerc0125: First Letters},
  year   = {2026},
  howpublished = {\url{https://github.com/StewartSethA/UrimAndThummim-PHerc0125}}
}
```

## Contact

GitHub: StewartSethA
