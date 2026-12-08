#!/bin/bash
# Blender re-renders of recorded flights: the content of blender_videos.zip in the data record. For illustration only,
# no result of the article uses them. Policy: GRU trained with DC-lambda, seed 1 (own training or trained_policies.zip).
#   1. export_flight.py (Isaac Sim, test protocol with the altitude limit, layouts of seed 4242):
#      t_mod06 layout 5 and all 16 layouts of a15_hard08
#   2. arena look (blender_flight_video.py, 48 samples): the t_mod06 flight, then compose_flight_video.py
#      -> blender_video/flight_blender.mp4, flight_blender_clean.mp4, preview_*.png
#   3. warehouse look (blender_warehouse_video.py): six stills of the t_mod06 flight (128 samples) and a contact sheet,
#      then the a15_hard08 layout-0 flight (64 samples, frames split over the GPUs), six stills of it, compose
#      (--beam) and a smaller copy for sharing (H.264, CRF 24)
#      -> blender_warehouse/stills/, warehouse_stills_sheet.jpg, a15_hard08_L00/flight_warehouse*.mp4
# Needs, besides Isaac Lab: Blender 4.5 LTS (BLENDER=<path to the blender executable>, default: blender on the PATH)
# with Cycles on an NVIDIA GPU (OptiX), the CC0 assets of fetch_blender_assets.py in ASSETS (default ~/blender/assets:
# polyhaven/ and human_base_meshes/), and the Lato fonts of compose_flight_video.py (Ubuntu: sudo apt install
# fonts-lato). Render time on the authors' two GPUs: about 1 h for the arena look and 8 h for the warehouse flight.
# Resumable: finished frames are kept (empty placeholder frames of an interrupted render are removed first).
# (flash_frames.txt in the archive lists the frames of the arena video that the authors rendered a second time while
# adjusting the colour of the detection flash, which is amber in the published script.)
#   BLENDER=~/blender/blender-4.5.15-linux-x64/blender bash scripts/uav_research/make_blender_videos.sh [out_dir]
# out_dir defaults to logs/analysis, where blender_video/ and blender_warehouse/ are written as in the archive.
set -e
cd "$(dirname "$0")/../.."
source scripts/uav_research/launcher_env.sh  # Python environment, GPUS, memory caps
unset DISPLAY
OUT=${1:-logs/analysis}
V=$OUT/blender_video; W=$OUT/blender_warehouse; L0=$W/a15_hard08_L00
mkdir -p $V $W/flights_a15_hard08 $L0
BLENDER=${BLENDER:-blender}
ASSETS=${ASSETS:-~/blender/assets}
"$BLENDER" --version | head -1
CF=$(ls "$CONDA_PREFIX"/lib/python3.11/site-packages/isaacsim/extscache/omni.warp.core-*/warp/examples/assets/crazyflie.usd | head -1)
HUM=$ASSETS/human_base_meshes/human-base-meshes-bundle-v1.4.1/human_base_meshes_bundle.blend
[ -f "$HUM" ] && [ -d $ASSETS/polyhaven ] || { echo "assets missing: see scripts/uav_research/fetch_blender_assets.py"; exit 1; }
RUN=$(ls -d logs/rsl_rl/sar_arena12_gru_dualclip_lamsched/*gru_dualclip_lamsched_s1 | tail -1)
LIM="altitude_limit=4.9 altitude_limit_gain=2.0"
FV=$V/flight_t_mod06_gru_dualclip_lamsched_L5.npz
cap() { systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 "$@"; }

# 1. flights
[ -f $FV ] || CUDA_VISIBLE_DEVICES=$(gpu_of 0) cap ./isaaclab.sh -p scripts/uav_research/export_flight.py \
  --condition t_mod06 --set $LIM --layout 5 --agent $RUN --out $FV --headless > $V/export_flight.log 2>&1
[ -f $W/flights_a15_hard08/flight_L15.npz ] || CUDA_VISIBLE_DEVICES=$(gpu_of 0) cap ./isaaclab.sh -p \
  scripts/uav_research/export_flight.py --condition a15_hard08 --set $LIM --all_layouts --agent $RUN \
  --out $W/flights_a15_hard08 --headless > $W/flights_a15_hard08/export.log 2>&1
[ -f $W/$(basename $FV) ] || cp $FV $W/; [ -f $L0/flight_L00.npz ] || cp $W/flights_a15_hard08/flight_L00.npz $L0/

# render <script> <flight> <out dir> <samples>: all frames, split over the GPUs in GPUS, then wait
render() {
  local s=$1 f=$2 o=$3 n=$4 tot k a b
  mkdir -p $o/frames; find $o/frames -name '*.png' -size 0 -delete
  local extra=(--crazyflie "$CF"); [[ $s == *warehouse* ]] && extra+=(--assets "$ASSETS/polyhaven" --humans "$HUM")
  "$BLENDER" -b -P $s -- --flight $f --out $o "${extra[@]}" --no_render > $o/scene.log 2>&1
  tot=$(grep -o "\[blend\] frames [0-9]*" $o/scene.log | awk '{print $3}')
  local ng=${#_GPU_LIST[@]}
  for ((k = 0; k < ng; k++)); do
    a=$((k * tot / ng + 1)); b=$(((k + 1) * tot / ng))
    CUDA_VISIBLE_DEVICES=$(gpu_of $k) cap "$BLENDER" -b -P $s -- --flight $f --out $o "${extra[@]}" \
      --frames $a $b --samples $n > $o/render_gpu$k.log 2>&1 &
    sleep 200  # stagger the scene builds
  done
  wait
  echo "$o: $(ls $o/frames/*.png | wc -l) of $tot frames"
}

# 2. arena look
S1=scripts/uav_research/blender_flight_video.py
[ -f $V/flight_blender.mp4 ] || { render $S1 $FV $V 48; python scripts/uav_research/compose_flight_video.py $V $FV; }

# 3. warehouse look
S2=scripts/uav_research/blender_warehouse_video.py
WH=(--crazyflie "$CF" --assets "$ASSETS/polyhaven" --humans "$HUM")
[ -f $W/stills/still_0990.png ] || CUDA_VISIBLE_DEVICES=$(gpu_of 0) cap "$BLENDER" -b -P $S2 -- --flight $FV --out $W "${WH[@]}" \
  --still 30 100 300 420 650 990 > $W/stills.log 2>&1
python - "$W" <<'PY'
import sys
from PIL import Image
d = sys.argv[1]
ims = [Image.open(f"{d}/stills/still_{f:04d}.png").convert("RGB").resize((960, 540)) for f in (30, 100, 300, 420, 650, 990)]
sheet = Image.new("RGB", (3 * 960 + 32, 2 * 540 + 24), "white")
for i, im in enumerate(ims):
    sheet.paste(im, (8 + (i % 3) * 968, 8 + (i // 3) * 548))
sheet.save(f"{d}/warehouse_stills_sheet.jpg", quality=90)
PY
[ -f $L0/stills/still_5000.png ] || CUDA_VISIBLE_DEVICES=$(gpu_of 0) cap "$BLENDER" -b -P $S2 -- --flight $L0/flight_L00.npz \
  --out $L0 "${WH[@]}" --still 40 100 700 2200 3600 5000 > $L0/stills.log 2>&1
if [ ! -f $L0/flight_warehouse.mp4 ]; then
  render $S2 $L0/flight_L00.npz $L0 64
  python scripts/uav_research/compose_flight_video.py $L0 $L0/flight_L00.npz --beam --prefix flight_warehouse
fi
FF=$(python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
[ -f $L0/flight_warehouse_share.mp4 ] || "$FF" -y -loglevel error -i $L0/flight_warehouse.mp4 -c:v libx264 -crf 24 \
  -preset slow -pix_fmt yuv420p -an $L0/flight_warehouse_share.mp4
echo "done: $(ls $V/*.mp4 $L0/*.mp4 | wc -l) videos in $OUT"
