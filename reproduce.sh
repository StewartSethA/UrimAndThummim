#!/bin/bash
# Reproduce the PHerc0125 First Letters image from the CT volume, the submitted mesh and the public weights.
# Box: segment PHerc0125_full_w068-096, canvas rows 8832-14080, columns 57800-65900 (9.4997 um per canvas px, render scale 0.9855).
# Run from the repository root after the set-up in README.md.   usage: VOL=/path/PHerc0125.zarr MESH=/path/PHerc0125_full_w068-096 [GPU=0] [OUT=out] bash reproduce.sh
set -e
: "${VOL:?set VOL to the PHerc0125 CT zarr (level 0, uncompressed 128^3 chunks)}"; : "${MESH:?set MESH to the mesh dir PHerc0125_full_w068-096 (x.tif y.tif z.tif meta.json)}"
GPU=${GPU:-0}; OUT=${OUT:-out}; mkdir -p $OUT/upright; export CUDA_VISIBLE_DEVICES=$GPU
Y0=8832; Y1=14080; X0=57800; X1=65900; BOX=bbox_r${Y0}_c${X0}
STRIPS="s0:57800:59953 s1:59825:61978 s2:61850:64003 s3:63875:65900"     # four column strips, 128 px overlaps
ST=""
for s in $STRIPS; do IFS=: read n x0 x1 <<< "$s"
  python urim/ink_infer.py --manifest configs/manifest_priyank_softloss_P128S32_rot4.json --seg $MESH --vol $VOL --scale 0.9855 --faces rev \
    --batch 8 --S 32 --rect $Y0 $Y1 $x0 $x1 --name priyank_softloss_P128S32_rot4_$n --seg-name PHerc0125_full_w068-096 --out $OUT/$n --pool-gb 3 --io-threads 8 --compile on
  ST="$ST $x0:$OUT/$n/priyank_softloss_P128S32_rot4_${n}_rev.png"
done
python urim/stitch_strips.py $OUT/priyank_S32rot4__$BOX.png $ST
python urim/consensus.py max $OUT/consensus_max__$BOX.png $OUT/priyank_S32rot4__$BOX.png data/reader_v3_stock_P384_rev__${BOX}__upright.png
# the image keeps the submission's own name and legend (region id "regionC_consensus_max"), so it can be compared with the submitted file
python urim/make_image.py --region regionC_consensus_max --crop $Y0 $Y1 $X0 $X1 --ink-map $OUT/consensus_max__$BOX.png --mesh $MESH --vol $VOL \
  --scale 0.9855 --out $OUT/image --rot 180 --jpeg
python - "$OUT" "$BOX" <<'PY'
import sys, numpy as np
from PIL import Image
o, b = sys.argv[1:3]
for n in (f"priyank_S32rot4__{b}", f"consensus_max__{b}"):    # upright copies of the maps for viewing (the maps above stay in the canvas frame)
    a = np.asarray(Image.open(f"{o}/{n}.png")); Image.fromarray(np.ascontiguousarray(a[::-1, ::-1])).save(f"{o}/upright/{n}__upright.png")
PY
python verify/verify.py $OUT
