#!/bin/bash
# Episode maps + Isaac Sim videos, ALL 12 policies x ALL 46 test conditions. 6 networks (MLP, GRU, LSTM,
# GTrXL, xLSTM, Mamba) x PPO (top row) / dual-clip + lambda-schedule (bottom row), each the seed closest to its cell
# median (limiter re-test, all 46 conditions). Test-time altitude limit 4.9 m (gain 2/s) as in the main results.
# Per condition <c>/: record_episodes.py (16 layouts, seed 4242) -> plot_episodes.py (2 x 6 maps of 3 layouts, overview,
# GIFs, layouts.txt) -> record_video.py on the first "policies disagree most" layout (12 MP4 + grid.mp4 2 x 6).
# Lanes: recording on two lanes over the GPUs in GPUS (alternating conditions), videos on the first GPU (in priority
# order, after recording). One GPU is enough. The 12 policies are the authors' median seeds (RUN below): with your own
# training, set them to the seeds closest to the median of your cells.
# Resumable: re-run; finished steps are skipped. Start (detached):
#   setsid nohup bash scripts/uav_research/make_arena12_episodes_videos.sh [out_dir] \
#     > run.out 2>&1 < /dev/null &
# Deterministic inputs: the same 16 layouts per condition for every policy (torch seed 4242 before each
# reset), the same checkpoints (model_1499.pt), deterministic policy actions (inference = mean action).
cd "$(dirname "$0")/../.."
D=${1:-logs/analysis/episodes_videos}  # output folder (argument 1; reproduce_arena12_paper.sh reads logs/analysis/episodes_videos)
mkdir -p $D
exec 8> $D/.launcher.lock
flock -n 8 || { echo "another launcher is already running"; exit 0; }
source scripts/uav_research/launcher_env.sh  # Python environment, GPUS, memory caps
unset DISPLAY
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
R=logs/rsl_rl
TASK=Isaac-UAV-SAR-Arena12-Direct-v0
LIM="altitude_limit=4.9 altitude_limit_gain=2.0"
# all 46 test conditions, priority order: 3 showcase conditions, then standard, long (12 m) and 15 m conditions
CONDS=$(python -c "
import sys; sys.path.insert(0, 'scripts/uav_research')
from evaluate_conditions import TIER_CONDITIONS as T, ARENA15_CONDITIONS as A
first = ['t_easy01', 't_mod06', 'a15_mod06']
std = [c for c, v in T.items() if v.get('battery_endurance_s', 50.0) == 50.0]
lng = [c for c, v in T.items() if v.get('battery_endurance_s', 50.0) != 50.0]
print(' '.join(first + [c for c in std + lng + list(A) if c not in first]))")
# run folder of a cell and seed (local names start with the training date and time, published names do not)
rundir() { ls -d "$R/$1"/*"$2" | tail -1; }
declare -A RUN=(
  [mlp_ppo]=$(rundir sar_arena12_mlp_ppo mlp_ppo_s2)
  [gru_ppo]=$(rundir sar_arena12_gru_ppo gru_ppo_s1)
  [lstm_ppo]=$(rundir sar_arena12_lstm_ppo lstm_ppo_s4)
  [gtrxl_ppo]=$(rundir sar_arena12_gtrxl_ppo gtrxl_ppo_s2)
  [xlstm_ppo]=$(rundir sar_arena12_xlstm_ppo xlstm_ppo_s4)
  [mamba_ppo]=$(rundir sar_arena12_mamba_ppo mamba_ppo_s5)
  [mlp_both]=$(rundir sar_arena12_mlp_dualclip_lamsched mlp_dualclip_lamsched_s1)
  [gru_both]=$(rundir sar_arena12_gru_dualclip_lamsched gru_dualclip_lamsched_s1)
  [lstm_both]=$(rundir sar_arena12_lstm_dualclip_lamsched lstm_dualclip_lamsched_s4)
  [gtrxl_both]=$(rundir sar_arena12_gtrxl_dualclip_lamsched gtrxl_dualclip_lamsched_s1)
  [xlstm_both]=$(rundir sar_arena12_xlstm_dualclip_lamsched xlstm_dualclip_lamsched_s2)
  [mamba_both]=$(rundir sar_arena12_mamba_dualclip_lamsched mamba_dualclip_lamsched_s5)
)
declare -A NET=([mlp]=MLP [gru]=GRU [lstm]=LSTM [gtrxl]=GTrXL [xlstm]=xLSTM [mamba]=Mamba)
ORDER="mlp_ppo gru_ppo lstm_ppo gtrxl_ppo xlstm_ppo mamba_ppo mlp_both gru_both lstm_both gtrxl_both xlstm_both mamba_both"
name() { local n=${1%_*} v=${1##*_}; [ $v = ppo ] && echo "${NET[$n]}, PPO" || echo "${NET[$n]}, dual-clip + lambda-sched."; }
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $D/launcher.log; }
run() { systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 -p RuntimeMaxSec=10800 "$@"; }
mem_ok() { while [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt 6 ]; do sleep 30; done; }
nrec() { ls $D/$1/raw/*.npz 2>/dev/null | wc -l; }

record_lane() {  # lane gpu: conditions i with i % 2 == lane
  local lane=$1 gpu=$2 i=0 c O A
  for c in $CONDS; do
    i=$((i + 1)); [ $(((i - 1) % 2)) -eq $lane ] || continue
    O=$D/$c; mkdir -p $O/raw
    for attempt in 1 2; do
      A=(); for k in $ORDER; do [ -f $O/raw/$k.npz ] || A+=("$k@${RUN[$k]}"); done
      [ ${#A[@]} -eq 0 ] && break
      mem_ok; log "record $c (${#A[@]} policies) gpu$gpu"
      CUDA_VISIBLE_DEVICES=$gpu run ./isaaclab.sh -p scripts/uav_research/record_episodes.py --task $TASK --condition $c \
        --set $LIM --num_envs 16 --seed 4242 --out $O/raw --agents "${A[@]}" --headless >> $O/record.log 2>&1
      log "record $c exit $?"
    done
    [ $(nrec $c) -ge 12 ] || { log "record $c incomplete"; touch $O/.record_failed; continue; }
    if [ ! -f $O/layouts.txt ]; then
      python scripts/uav_research/plot_episodes.py $O > $O/plot.log 2>&1; log "plot $c exit $?"
    fi
  done
}

video_lane() {
  local c O lay sp A w
  for c in $CONDS; do
    O=$D/$c
    w=0; while [ ! -f $O/layouts.txt ] && [ ! -f $O/.record_failed ] && [ $w -lt 1080 ]; do sleep 20; w=$((w + 1)); done
    [ -f $O/layouts.txt ] || { log "video $c skipped (no maps)"; continue; }
    [ -f $O/video/grid.mp4 ] && continue
    lay=$(awk '{print $2}' $O/layouts.txt); sp=2
    [[ $c == t_easy01 || $c == t_easy02 || $c == t_easy04 || $c == t_easy06 || $c == t_easy08 || $c == t_easy09 || \
       $c == t_mod01 || $c == t_mod07 || $c == t_mod09 || $c == t_hard02 || $c == t_comb0[2489] ]] || sp=4
    A=(); for k in $ORDER; do A+=("$(name $k)@${RUN[$k]}"); done
    mem_ok; log "video $c layout $lay speed x$sp"
    CUDA_VISIBLE_DEVICES=$(gpu_of 0) run ./isaaclab.sh -p scripts/uav_research/record_video.py --task $TASK --condition $c --set $LIM \
      --num_envs 16 --seed 4242 --layout $lay --speed $sp --out $O/video --agents "${A[@]}" --headless \
      --enable_cameras > $O/video.log 2>&1
    log "video $c exit $?"
  done
}

log "start: $(echo $CONDS | wc -w) conditions"
record_lane 0 $(gpu_of 1) &
sleep 90
record_lane 1 $(gpu_of 0) &
sleep 90
video_lane &
wait
log "all maps and videos done ($(ls $D/*/video/grid.mp4 2>/dev/null | wc -l) grid videos, $(ls $D/*/layouts.txt 2>/dev/null | wc -l) map sets)"
