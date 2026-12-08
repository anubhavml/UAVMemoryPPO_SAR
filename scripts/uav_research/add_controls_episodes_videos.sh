#!/bin/bash
# Adds the memoryless controls B and C to the episode maps and videos of make_arena12_episodes_videos.sh:
#   B = parameter-matched MLP 'mlpwide' (Isaac-UAV-SAR-Arena12-Direct-v0)
#   C = MLP with the true position (Isaac-UAV-SAR-Arena12-PrivPos-Direct-v0; same layouts for the same seed, checked)
# each PPO and dual-clip + lambda-schedule, the seed closest to its cell median over the 46 conditions (limiter test).
# Per condition <c>/: record_episodes.py for B and C (same 16 layouts, seed 4242) -> plot_episodes.py --keep-layouts
# (2 x 8 maps, overview, GIFs on the SAME layouts as before) -> record_video.py --no_grid for B and C on the filmed
# layout -> check_grid_videos.py --fix rebuilds every grid.mp4 as 2 x 8 (480 x 270 panels) from the 16 single videos.
# Two GPU lanes (alternating conditions). Resumable: re-run; finished steps are skipped. Start (detached):
#   setsid nohup bash scripts/uav_research/add_controls_episodes_videos.sh \
#     logs/analysis/episodes_videos > run_bc.out 2>&1 < /dev/null &
cd "$(dirname "$0")/../.."
D=${1:?usage: add_controls_episodes_videos.sh <episodes_videos folder of make_arena12_episodes_videos.sh>}
exec 8> $D/.launcher_bc.lock
flock -n 8 || { echo "another launcher is already running"; exit 0; }
source scripts/uav_research/launcher_env.sh  # Python environment, GPUS, memory caps
unset DISPLAY
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
R=logs/rsl_rl
TASK=Isaac-UAV-SAR-Arena12-Direct-v0
TASK_C=Isaac-UAV-SAR-Arena12-PrivPos-Direct-v0
LIM="altitude_limit=4.9 altitude_limit_gain=2.0"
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
  [mlpwide_ppo]=$(rundir sar_arena12_mlpwide_ppo mlpwide_ppo_s4)
  [mlpwide_both]=$(rundir sar_arena12_mlpwide_dualclip_lamsched mlpwide_dualclip_lamsched_s2)
  [mlppos_ppo]=$(rundir sar_arena12privpos_mlp_ppo mlp_ppo_privpos_s1)
  [mlppos_both]=$(rundir sar_arena12privpos_mlp_dualclip_lamsched mlp_dualclip_lamsched_privpos_s5)
)
declare -A LABEL=([mlpwide_ppo]="MLP wide (B), PPO" [mlpwide_both]="MLP wide (B), dual-clip + lambda-sched."
                  [mlppos_ppo]="MLP + position (C), PPO" [mlppos_both]="MLP + position (C), dual-clip + lambda-sched.")
declare -A VFILE=([mlpwide_ppo]=MLP_wide_B_PPO [mlpwide_both]=MLP_wide_B_dual_clip_lambda_sched
                  [mlppos_ppo]=MLP_position_C_PPO [mlppos_both]=MLP_position_C_dual_clip_lambda_sched)
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $D/launcher_bc.log; }
run() { systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 -p RuntimeMaxSec=10800 "$@"; }
mem_ok() { while [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt 6 ]; do sleep 30; done; }

lane() {  # lane gpu: conditions i with i % 2 == lane
  local lane=$1 gpu=$2 i=0 c O A k task grp lay sp
  for c in $CONDS; do
    i=$((i + 1)); [ $(((i - 1) % 2)) -eq $lane ] || continue
    O=$D/$c
    [ -f $O/layouts.txt ] || { log "$c: no earlier maps (run make_arena12_episodes_videos.sh first); skipped"; continue; }
    # 1. record (B with the main task, C with the position task)
    for grp in B C; do
      if [ $grp = B ]; then task=$TASK; set -- mlpwide_ppo mlpwide_both; else task=$TASK_C; set -- mlppos_ppo mlppos_both; fi
      for attempt in 1 2; do
        A=(); for k in "$@"; do [ -f $O/raw/$k.npz ] || A+=("$k@${RUN[$k]}"); done
        [ ${#A[@]} -eq 0 ] && break
        mem_ok; log "record $c $grp gpu$gpu"
        CUDA_VISIBLE_DEVICES=$gpu run ./isaaclab.sh -p scripts/uav_research/record_episodes.py --task $task --condition $c \
          --set $LIM --num_envs 16 --seed 4242 --out $O/raw --agents "${A[@]}" --headless >> $O/record_bc.log 2>&1
        log "record $c $grp exit $?"
      done
    done
    # 2. maps, overview, GIFs on the same layouts (redone once when all 16 recordings exist)
    if [ $(ls $O/raw/*.npz | wc -l) -ge 16 ] && [ ! -f $O/.plot16_done ]; then
      python scripts/uav_research/plot_episodes.py $O --keep-layouts > $O/plot_bc.log 2>&1 && touch $O/.plot16_done
      log "plot $c exit $?"
    fi
    # 3. single videos of B and C on the filmed layout (first layout of layouts.txt is not filmed; see the main script)
    lay=$(awk '{print $2}' $O/layouts.txt); sp=2
    [[ $c == t_easy01 || $c == t_easy02 || $c == t_easy04 || $c == t_easy06 || $c == t_easy08 || $c == t_easy09 || \
       $c == t_mod01 || $c == t_mod07 || $c == t_mod09 || $c == t_hard02 || $c == t_comb0[2489] ]] || sp=4
    for grp in B C; do
      if [ $grp = B ]; then task=$TASK; set -- mlpwide_ppo mlpwide_both; else task=$TASK_C; set -- mlppos_ppo mlppos_both; fi
      A=(); for k in "$@"; do [ -s $O/video/${VFILE[$k]}.mp4 ] || A+=("${LABEL[$k]}@${RUN[$k]}"); done
      [ ${#A[@]} -eq 0 ] && continue
      mem_ok; log "video $c $grp layout $lay speed x$sp gpu$gpu"
      CUDA_VISIBLE_DEVICES=$gpu run ./isaaclab.sh -p scripts/uav_research/record_video.py --task $task --condition $c \
        --set $LIM --num_envs 16 --seed 4242 --layout $lay --speed $sp --out $O/video --agents "${A[@]}" --headless \
        --enable_cameras --no_grid >> $O/video_bc.log 2>&1
      log "video $c $grp exit $?"
    done
  done
}

log "start: $(echo $CONDS | wc -w) conditions"
lane 0 $(gpu_of 1) &
L0=$!
sleep 60
lane 1 $(gpu_of 0) &
L1=$!
wait $L0 $L1
log "recordings, maps and single videos done; rebuilding grids (2 x 8)"
python scripts/uav_research/check_grid_videos.py $D --fix > $D/check_grids_bc.log 2>&1
log "grids: $(tail -1 $D/check_grids_bc.log)"
python scripts/uav_research/check_grid_videos.py $D > $D/check_grids_bc_final.log 2>&1
log "final check: $(tail -1 $D/check_grids_bc_final.log)"
