#!/bin/bash
# Limiter re-test: all 6 networks x {ppo, dualclip_lamsched ("both")} x seeds 1-5 = 60 ORIGINAL policies,
# tested WITH the altitude limiter (altitude_limit=4.9 m, gain 2/s; ceiling termination still at 5 m) on the 46
# conditions. Same protocol as the grid test (Isaac-UAV-SAR-Arena12-Direct-v0, test seed 6, 512 envs, model_1499.pt).
#
# Priority order (stop any time; earlier phases stay usable):
#   phase 1: MLP, GRU, LSTM            x 32 long-mission + 15 m conditions   (~6-7 h)
#   phase 2: GTrXL, xLSTM, Mamba       x 32 long-mission + 15 m conditions   (~7-8 h)
#   phase 3: all 6 networks            x 14 training-battery conditions      (~2-3 h)
#   phase 4 (only with WITH_BASELINES=1): the 3 classical baselines (scheduler.BASELINES: lawnmower, belief, lawnmower_priv; frozen tuned
#            parameters) x all 46 conditions, same limiter -> testseed6/<cond>/baselines.csv (~2-3 h)
# One job = one (network, condition) with 10 policies. LANES parallel lanes (default 6, spread over the GPUs in GPUS) pull jobs
# from a shared queue. Live adjustment: echo N > <D>/max_lanes  -> lanes numbered >= N stop after their current job
# (raising N again needs a re-run of this script; finished work is skipped).
# Each process: 10 GB RAM cap, start only when MemAvailable >= 6 GB. Resumable: re-run this script; finished
# (network, condition) CSVs are skipped and evaluate_sar.py skips policies already in a partial CSV.
#
# Start (detached, survives closing the terminal):
#   setsid nohup bash scripts/uav_research/run_limiter_retest.sh \
#     > logs/eval/test_main/run.out 2>&1 < /dev/null &
# Dry run (lists jobs, runs nothing):  DRY=1 bash scripts/uav_research/run_limiter_retest.sh
# Progress:  grep -c " end " logs/eval/test_main/launcher.log   (276 jobs in total, 322 with WITH_BASELINES=1)
#
# Self-healing (no manual action needed):
#  - only one launcher instance runs at a time (lock file); a second start exits immediately
#  - starts the RAM watchdog if it is not running (3 GB threshold, kills the largest test process, which is retried)
#  - each test process is killed after 2 h (systemd RuntimeMaxSec) so a hung simulation cannot block a lane
#  - failed / killed / timed-out jobs are retried: up to 3 passes over the queue (finished work is skipped)
#  - RAM shortage: if the watchdog has to kill a test (MemAvailable < 3 GB), the launcher drops to 4 lanes
#    automatically (max_lanes=4) for the rest of the run; the killed job is retried in the next pass
#  - NOT covered: a server reboot stops it; re-run the start command after a reboot (it resumes)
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

# job list in priority order
Q=$D/jobs.txt; mkdir -p $D
: > $Q
for n in mlp gru lstm; do for c in $LONG; do echo "$n $c" >> $Q; done; done
for n in gtrxl xlstm mamba; do for c in $LONG; do echo "$n $c" >> $Q; done; done
for n in mlp gru lstm gtrxl xlstm mamba; do for c in $SHORT; do echo "$n $c" >> $Q; done; done
[ "${WITH_BASELINES:-0}" = 1 ] && for c in $LONG $SHORT; do echo "baseline $c" >> $Q; done
BASELINES=$(python3 -c "
import sys; sys.path.insert(0, 'scripts/uav_research')
import re; src = open('scripts/uav_research/scheduler.py').read()
m = re.search(r'^BASELINES = (\[.*?\])', src, re.S | re.M); print(' '.join(eval(m.group(1))))")
NJOBS=$(wc -l < $Q)

runs_of() { ls -d $R/sar_arena12_$1_ppo/*_s[1-5] $R/sar_arena12_$1_dualclip_lamsched/*_s[1-5]; }
is_done() { local need=11; [[ $1 == */baselines.csv ]] && need=4; [ -f $1 ] && [ $(grep -c . $1) -ge $need ]; }

if [ -n "$DRY" ]; then
  echo "$NJOBS jobs; long=$(echo $LONG | wc -w) short=$(echo $SHORT | wc -w)"
  for n in mlp gru lstm gtrxl xlstm mamba; do echo "$n: $(runs_of $n | wc -l) policies"; done
  echo "baselines: $BASELINES"
  echo "already done: $(while read n c; do f=$D/testseed6/$c/$n.csv; [ $n = baseline ] && f=$D/testseed6/$c/baselines.csv; is_done $f && echo x; done < $Q | wc -l)"
  head -2 $Q; echo ...; tail -1 $Q
  exit 0
fi

missing=""; for n in mlp gru lstm gtrxl xlstm mamba; do
  [ $(runs_of $n 2>/dev/null | wc -l) -ge 10 ] || missing="$missing $n"; done
[ -z "$missing" ] || { echo "not all 10 policies (PPO and DC-lambda, seeds 1-5) are trained for:$missing." \
  "Wait until run_batch.sh all has finished (bash scripts/uav_research/status.sh), or unzip trained_policies.zip."; exit 1; }
exec 8> $D/.launcher.lock
flock -n 8 || { echo "another launcher is already running"; exit 0; }
source scripts/uav_research/launcher_env.sh  # Python environment, GPUS, memory caps
mem_ok() { while [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt 6 ]; do sleep 30; done; }
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $D/launcher.log; }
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
  ( flock 9; i=$(cat $D/.next); echo $((i + 1)) > $D/.next; echo $i ) 9> $D/.lock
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
    out=$D/testseed6/$c/$n.csv; [ $n = baseline ] && out=$D/testseed6/$c/baselines.csv
    fix_header $out
    is_done $out && continue
    mem_ok; mkdir -p $D/testseed6/$c
    log "start $n $c gpu$gpu"
    if [ $n = baseline ]; then
      CUDA_VISIBLE_DEVICES=$gpu systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 -p RuntimeMaxSec=7200 \
        ./isaaclab.sh -p scripts/uav_research/evaluate_baselines.py --task $TASK --condition $c \
        --set altitude_limit=4.9 altitude_limit_gain=2.0 --num_envs 512 --seed 6 --baselines $BASELINES \
        --out $out --per_episode $D/testseed6/episodes_baselines --headless >> $D/testseed6/$c/baselines.log 2>&1
    else
      CUDA_VISIBLE_DEVICES=$gpu systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 -p RuntimeMaxSec=7200 \
        ./isaaclab.sh -p scripts/uav_research/evaluate_sar.py --task $TASK --condition $c \
        --set altitude_limit=4.9 altitude_limit_gain=2.0 --num_envs 512 --seed 6 --runs $(runs_of $n) \
        --checkpoint model_1499.pt --out $out --per_episode $D/testseed6/episodes --headless >> $D/testseed6/$c/$n.log 2>&1
    fi
    log "end $n $c exit $?"
  done
}
out_of() { [ $1 = baseline ] && echo $D/testseed6/$2/baselines.csv || echo $D/testseed6/$2/$1.csv; }
remaining() { local n c k=0; while read n c; do is_done $(out_of $n $c) || k=$((k + 1)); done < $Q; echo $k; }

# RAM watchdog (if not running); remember how many kills it has logged so far
WDLOG=logs/eval/test_without_limit/ram_watchdog.log
WD0=$(grep -c "LOW RAM" $WDLOG 2>/dev/null); WD0=${WD0:-0}
pgrep -f ram_watchdog.sh > /dev/null || { setsid nohup bash scripts/uav_research/ram_watchdog.sh \
  logs/eval/test_without_limit/ram_watchdog.log 3 > /dev/null 2>&1 < /dev/null & log "started RAM watchdog"; }

LANES=${LANES:-$(cat $D/max_lanes 2>/dev/null || echo 6)}
[ "$LANES" -ge 1 ] 2>/dev/null || LANES=6
echo $LANES > $D/max_lanes
for pass in 1 2 3; do
  left=$(remaining)
  [ $left -eq 0 ] && break
  echo 0 > $D/.next
  log "pass $pass: $left of $NJOBS jobs to do, $LANES lanes"
  for ((k = 0; k < LANES; k++)); do lane $k $(gpu_of $k) & sleep 60; done
  wait
done
left=$(remaining)
if [ $left -eq 0 ]; then log "all limiter re-test jobs done"
else log "finished 3 passes, $left jobs still incomplete (see testseed6/<cond>/<net>.log)"; fi
