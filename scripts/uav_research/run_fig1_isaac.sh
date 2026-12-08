#!/bin/bash
# Fig. 1 panel (a), Isaac-only: re-film the t_mod06 layout-5 episode of GRU + dual-clip + lambda-sched. (the same
# policy / layout / seed as the video) at 2560 x 1440 with the Crazyflie USD as an enlarged UAV marker, then
# build the combined figure (Isaac frame + footprint / beams overlays from the exact state + schematic panels b-d).
# Usage: bash scripts/uav_research/run_fig1_isaac.sh logs/analysis/fig1_frame   (the folder reproduce_arena12_paper.sh reads)
set -e
cd "$(dirname "$0")/../.."
O=${1:?out dir}; mkdir -p $O
source scripts/uav_research/launcher_env.sh  # Python environment, GPUS, memory caps
unset DISPLAY; export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
RUN=$(ls -d logs/rsl_rl/sar_arena12_gru_dualclip_lamsched/*gru_dualclip_lamsched_s1 | tail -1)
# the filmed layout of the t_mod06 test video: second entry of episodes_videos/t_mod06/layouts.txt (5 in the published data)
LAYOUT=${LAYOUT:-$(awk '{print $2}' logs/analysis/episodes_videos/t_mod06/layouts.txt 2>/dev/null || echo 5)}
systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 -p RuntimeMaxSec=3600 \
  ./isaaclab.sh -p scripts/uav_research/record_fig1_frame.py --condition t_mod06 \
  --set altitude_limit=4.9 altitude_limit_gain=2.0 --num_envs 16 --seed 4242 --layout $LAYOUT \
  --steps 300 412 520 --uav_scale 12 16 20 --res 2560 1440 --agent $RUN --out $O --headless --enable_cameras \
  > $O/record.log 2>&1
for j in $O/step*.json; do
  b=${j%.json}
  for sc in 12 16 20; do
    g=$(python3 -c "print(0.068*$sc)")  # beams / cone edges start outside the enlarged UAV model (paper: step 300, scale 16)
    python scripts/uav_research/make_fig1_combined.py --frame ${b}_scale${sc}.png --state $j --gap_m $g --out $O/fig_$(basename $b)_scale$sc \
      >> $O/figs.log 2>&1
  done
done
echo "done: $(ls $O/fig_*/fig1_combined.png | wc -l) figures" | tee -a $O/figs.log
