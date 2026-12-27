# Method

## Summary

We read ink on PHerc0125 from segment `PHerc0125_full_w068-096`, windings 68-96 of one spiral fitted to the whole scroll height and flattened into a tifxyz mesh with the lasagna solver. I built a memory-optimized version of the spiral fitter ([villa PR #2588](https://github.com/ScrollPrize/villa/pull/2588)) so that whole-height fits run on older GPUs with 32 GB of VRAM or less. Cheaper models, including the public reader_v3, first screened the segment for ink. Priyank Aranke's published Studio soft-loss model, never trained on PHerc0125, then ran over the whole segment, and I chose the most promising area by eye: canvas rows 8832-14080, columns 57800-65900. On that area I ran Priyank's model at stride 32 with a 4-rotation average and combined the result with the stock reader_v3 map of the same area by a pixel-wise maximum, after stretching each map to its own 1st-99.5th percentile range. The image shows that map over the CT surface, turned 180 degrees for reading.

## 1. Data

- **Scroll and volume:** PHerc0125, volume `20250821151825-9.362um-113keV` (voxel 9.362 um, 113 keV).
- **Surface:** segment `PHerc0125_full_w068-096`, windings 68-96 of one global spiral fit over the whole scroll height.
  - **Flattening:** the lasagna forward flatten solver in three stages of 4,500, 1,000 and 1,000 steps (recorded in `meta.json` > `fit_config`).
  - **Mesh:** tifxyz, 928 x 16,422 grid cells of 20 voxels.
- **Distortion:** per-cell edge length in the volume / 20 voxels, p10 / p50 / p90:
  - along rows: 0.796 / 0.892 / 0.992
  - along columns: 1.011 / 1.089 / 1.213
  - cell area ratio: 0.866 / 0.965 / 1.083
  - The parametrisation is close to area-preserving; letter shapes can be stretched by up to about 10 % between the two directions.
- **Canvas:** 9.4997 um per pixel (render scale 0.9855 of the voxel), 18,291 x 323,678 px.
- **Face:** ink is read on the reversed plane order. The other face, which is crusted on this scroll, is the negative control.

## 2. Ink model

- **Network:** Priyank Aranke's Studio soft-loss EMA (release `studio-softloss-20261023` of github.com/priyankaranke/vesuvius-studio-multiscroll-cpt), unchanged. It is `DeepResidualUNet` (223,355,921 parameters), reading 16 planes (offsets -8..+7 around the surface) in 128 px windows, with the author's preprocessing (clamp to [0, 200], divide by 255).
- **Weights:** SHA-256 `96b326286e38de99047f7cab36170c53749a18d5f43e5fde0c7c20f2980b0e90`. Licences stated by the author: weights CC BY-NC 4.0, code MIT.
- **Training data (author's description):** labels of PHerc0814, PHerc0841 and PHerc0009B, then twelve other scroll groups with those three replayed, then a soft-loss fine-tune. PHerc0125 is not in the author's data lists.

## 3. Choice of area

- **Screen:** cheaper models, including the public reader_v3, first screened the segment for ink.
- **Whole-segment pass:** Priyank's model then ran over the whole segment at stride 96.
- **Choice:** a person chose the most promising area by eye on that map.

## 4. Ink map of the area

- **Run:** Priyank's model on 128 px windows at stride 32. Each window was run at 0, 90, 180 and 270 degrees, rotated back and averaged.
- **Blend:** overlapping windows are blended with a Hann window. The area was run as four column strips that overlap by 128 px, joined with a linear ramp across each overlap.

## 5. Consensus with reader_v3

- **Second map:** the stock reader_v3 ink model (window 384 px, stride 192) of the same segment and face. Its crop of the area is shipped as `data/reader_v3_stock_P384_rev__bbox_r8832_c57800__upright.png`, stored turned 180 degrees for reading.
- **Combination:** each map is stretched over the area's valid pixels so that its 1st percentile maps to 0 and its 99.5th to 1 (clipped), and the image uses the pixel-wise **maximum**.
- **Coverage rule:** an input covering less than 20 % of the valid pixels is dropped. A third map that was requested had no data in the area and contributed nothing.
- **Effect:** reader_v3 adds about 9 % more ink-like area than Priyank's map alone (pixels >= 0.5 after stretching: Priyank 7.7 % of the area, reader_v3 3.0 %, maximum 8.4 %). 77 % of reader_v3's ink-like pixels are also Priyank's, and Pearson r between the maps is 0.65.
- **Caveat:** a maximum adds every stroke either model draws, so it raises recall and false positives together.

## 6. Image

The ink map is overlaid on the CT surface of the same mesh, and the image is turned 180 degrees for reading.

## 7. Validation and controls

- **Rotation average, held out:** on the author's PHerc0841 holdout (53 labelled patches, one segment), the model without test-time augmentation scored AP 0.7536 / AUC 0.8251, matching the author's reported value; with the 4-rotation average it scored AP 0.7673 / AUC 0.8336. The AP gain is +0.0137 [0.0012, 0.0328], 95 % interval bootstrapped over patches.
- **Robustness:** on one 2.8 Mpx patch of this segment, Pearson r between stride 48 and stride 32 was 0.995, and between no augmentation and the rotation average 0.991.
- **Labels and control:** no labels exist on PHerc0125. The opposite (crusted) face, run with the same settings, is the negative control.

## 8. Human steps

A person chose the area, the orientation for reading and the judgement that the letters are legible. No letter is drawn by hand.
