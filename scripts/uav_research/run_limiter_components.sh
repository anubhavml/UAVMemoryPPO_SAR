#!/bin/bash
# Control A: re-test, WITH the altitude limiter (altitude_limit=4.9 m, gain 2/s), the policies that
# were so far tested only under the original protocol, so that every result in the paper uses one protocol:
#   components: dual-clip only + lambda-schedule only, 6 networks x 5 seeds          (60 policies)
#   controls:   ppo_floor05 (MLP, GRU, LSTM) + MLP dualclip_lamsched_cap1, 5 seeds   (20 policies)
# Same protocol as run_limiter_retest.sh (Isaac-UAV-SAR-Arena12-Direct-v0, test seed 6, 512 envs, model_1499.pt,
# 46 conditions). Output into the SAME folder as the main limiter re-test, as separate files:
#   logs/eval/test_main/testseed6/<cond>/<net>_components.csv   (10 policies)
#   logs/eval/test_main/testseed6/<cond>/controls.csv           (20 policies)
# One job = one (group, condition). 6 lanes, RAM-gated, per-process 10 GB cap and 2 h timeout, 3 passes, resumable.
# Start (detached):
#   setsid nohup bash scripts/uav_research/run_limiter_components.sh \
#     > logs/eval/test_main/run_components.out 2>&1 < /dev/null &
# Progress: grep -c " end " logs/eval/test_main/launcher_components.log   (322 jobs)
cd "$(dirname "$0")/../.."
D=logs/eval/test_main
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
R=$PWD/logs/rsl_rl
TASK=Isaac-UAV-SAR-Arena12-Direct-v0
read -r LONG SHORT < <(python3 -c "
import sys; sys.path.insert(0, 'scripts/uav_research')
from evaluate_conditions import TIER_CONDITIONS as T, ARENA15_CONDITIONS as A
long = [c for c, v in T.items() if v.get('battery_endurance_s', 50.0) != 50.0] + list(A)
short = [c for c, v in T.items() if v.get('battery_endurance_s', 50.0) == 50.0]
print(','.join(long), ','.join(short))")
LONG=${LONG//,/ }; SHORT=${SHORT//,/ }

# job list: controls first (they carry the mechanism result), then components by network
Q=$D/jobs_components.txt; mkdir -p $D
: > $Q
for c in $SHORT $LONG; do echo "controls $c" >> $Q; done
for n in mlp gru lstm gtrxl xlstm mamba; do for c in $SHORT $LONG; do echo "$n $c" >> $Q; done; done
BASELINES=$(python3 -c "
import sys; sys.path.insert(0, 'scripts/uav_research')
import re; src = open('scripts/uav_research/scheduler.py').read()
m = re.search(r'^BASELINES = (\[.*?\])', src, re.S | re.M); print(' '.join(eval(m.group(1))))")
NJOBS=$(wc -l < $Q)

runs_of() {
  if [ $1 = controls ]; then
    ls -d $R/sar_arena12_{mlp,gru,lstm}_ppo_floor05/*_s[1-5] $R/sar_arena12_mlp_dualclip_lamsched_cap1/*_s[1-5]
  else
    ls -d $R/sar_arena12_$1_dualclip/*_s[1-5] $R/sar_arena12_$1_lamsched/*_s[1-5]
  fi
}
out_of() { [ $1 = controls ] && echo $D/testseed6/$2/controls.csv || echo $D/testseed6/$2/$1_components.csv; }
is_done() { local need=11; [[ $1 == */controls.csv ]] && need=21; [ -f $1 ] && [ $(grep -c . $1) -ge $need ]; }

if [ -n "$DRY" ]; then
  echo "$NJOBS jobs; long=$(echo $LONG | wc -w) short=$(echo $SHORT | wc -w)"
  for n in controls mlp gru lstm gtrxl xlstm mamba; do echo "$n: $(runs_of $n | wc -l) policies"; done
  echo "already done: $(while read n c; do is_done $(out_of $n $c) && echo x; done < $Q | wc -l)"
  head -2 $Q; echo ...; tail -1 $Q
  exit 0
fi

exec 8> $D/.launcher_components.lock
flock -n 8 || { echo "another launcher is already running"; exit 0; }
source scripts/uav_research/launcher_env.sh  # Python environment, GPUS, memory caps
mem_ok() { while [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt 6 ]; do sleep 30; done; }
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $D/launcher_components.log; }
fix_header() {  # a process killed before its first flush can leave an empty or header-less CSV
  local f=$1
  [ -f $f ] || return
  if [ ! -s $f ]; then rm -f $f; return; fi
  if ! head -1 $f | grep -q '^run_dir,'; then
    local h=$(head -1 $(ls $D/testseed6/*/*.csv logs/eval/test_without_limit/testseed6/t_easy01/mlp.csv 2>/dev/null \
      | xargs grep -l '^run_dir,' | head -1))
    { echo "$h"; cat $f; } > $f.tmp && mv $f.tmp $f
  fi
}
next_job() {  # atomically take the next queue index
  ( flock 9; i=$(cat $D/.next_components); echo $((i + 1)) > $D/.next_components; echo $i ) 9> $D/.lock_components
}
lane() {  # lane_index gpu
  local k=$1 gpu=$2 i n c out
  while true; do
    if [ $(grep -c "LOW RAM" $WDLOG 2>/dev/null) -gt $WD0 ] && [ $(cat $D/max_lanes) -gt 4 ]; then
      echo 4 > $D/max_lanes; log "watchdog killed a test (RAM shortage) -> max_lanes 4"
    fi
    [ $k -ge $(cat $D/max_lanes 2>/dev/null || echo 99) ] && { log "lane $k stops (max_lanes)"; return; }
    i=$(next_job); [ $i -ge $NJOBS ] && return
    read n c < <(sed -n "$((i + 1))p" $Q)
    out=$(out_of $n $c)
    fix_header $out
    is_done $out && continue
    mem_ok; mkdir -p $D/testseed6/$c
    log "start $n $c gpu$gpu"
    CUDA_VISIBLE_DEVICES=$gpu systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 -p RuntimeMaxSec=7200 \
      ./isaaclab.sh -p scripts/uav_research/evaluate_sar.py --task $TASK --condition $c \
      --set altitude_limit=4.9 altitude_limit_gain=2.0 --num_envs 512 --seed 6 --runs $(runs_of $n) \
      --checkpoint model_1499.pt --out $out --per_episode $D/testseed6/episodes --headless >> ${out%.csv}.log 2>&1
    log "end $n $c exit $?"
  done
}
remaining() { local n c k=0; while read n c; do is_done $(out_of $n $c) || k=$((k + 1)); done < $Q; echo $k; }

# RAM watchdog (if not running); remember how many kills it has logged so far
WDLOG=logs/eval/test_without_limit/ram_watchdog.log
WD0=$(grep -c "LOW RAM" $WDLOG 2>/dev/null); WD0=${WD0:-0}
pgrep -f ram_watchdog.sh > /dev/null || { setsid nohup bash scripts/uav_research/ram_watchdog.sh \
  logs/eval/test_without_limit/ram_watchdog.log 3 > /dev/null 2>&1 < /dev/null & log "started RAM watchdog"; }

LANES=${LANES:-6}
[ "$LANES" -ge 1 ] 2>/dev/null || LANES=6
echo $LANES > $D/max_lanes
for pass in 1 2 3; do
  left=$(remaining)
  [ $left -eq 0 ] && break
  echo 0 > $D/.next_components
  log "pass $pass: $left of $NJOBS jobs to do, $LANES lanes"
  PIDS=(); for ((k = 0; k < LANES; k++)); do lane $k $(gpu_of $k) & PIDS+=($!); sleep 60; done
  wait "${PIDS[@]}"  # lanes only: a watchdog started above is also a child and never exits
done
left=$(remaining)
if [ $left -eq 0 ]; then log "all component/control re-test jobs done"
else log "finished 3 passes, $left jobs still incomplete (see testseed6/<cond>/<net>.log)"; fi
