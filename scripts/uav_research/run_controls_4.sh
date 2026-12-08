#!/bin/bash
# Control set 4 experiment, training + tests in one resumable launcher. Simulation only.
#   memory network fed the onboard position estimate: GRU on task Isaac-UAV-SAR-Arena12-EstPos-Direct-v0 (the normal
#   observation plus the estimate of the simple onboard estimator of control E: last fix + integrated noisy velocity,
#   same delay), PPO and dual-clip + GAE-lambda schedule, seeds 1-5                                (10 runs, ~3.6 h)
# Question: does a memory network add anything over the estimator-fed MLP (control E) once it receives the same
# estimate, and does the PPO change still help it more? (GRU only, as the strongest memory
# network under DC-lambda and the cheapest.)
# Then every new policy is tested with the altitude limit (4.9 m, gain 2/s) on the 46 conditions, test seed 6,
# 512 episodes, model_1499.pt, exactly as control sets 2 and 3 -> <E>/testseed6/<cond>/gru_estpos.csv
#
# Lanes: 4, each job goes to the GPU with booked room (start_gate). GPU booking as scheduler.py: GRU 3.8 GB, test 3.5,
# at most 19 GB per GPU. Host RAM: 4 jobs x ~4.3 GB within the 18 GB budget; every start waits for >= 6 GB
# MemAvailable and starts are >= 120 s apart. RAM watchdog (ram_watchdog.sh, 3 GB) is started if not running.
# A lane whose training queue is empty takes test jobs once all 10 runs are finished; a 5th lane runs tests only.
# Retries: 3 passes over both queues; unfinished training resumes from its latest complete checkpoint (run_grid.py).
#
# Start (detached; re-run the same command after a reboot, it resumes):
#   setsid nohup bash scripts/uav_research/run_controls_4.sh \
#     > logs/eval/test_controls_4/run.out 2>&1 < /dev/null &
# Dry run:   DRY=1 bash scripts/uav_research/run_controls_4.sh
# Progress:  cat logs/eval/test_controls_4/launcher.log
cd "$(dirname "$0")/../.."
E=logs/eval/test_controls_4
mkdir -p $E
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
R=$PWD/logs/rsl_rl
A12=Isaac-UAV-SAR-Arena12-Direct-v0
EP=Isaac-UAV-SAR-Arena12-EstPos-Direct-v0

# ---- training queue (longest first): task l2 l1 seed experiment-dir
TQ=$E/train_jobs.txt; : > $TQ
G() { echo "$EP gru $2 $1 sar_arena12estpos_gru_$2" >> $TQ; }
for k in 1 2 3 4 5; do G $k ppo; G $k dualclip_lamsched; done
NT=$(wc -l < $TQ)
run_name() { local task=$1 l2=$2 l1=$3 s=$4; [ $task = $EP ] && echo "${l2}_${l1}_estpos_s$s" || echo "${l2}_${l1}_s$s"; }
train_done() { local rn=$(run_name $1 $2 $3 $4) f  # dated (own training) or undated (trained_policies.zip) folder
  for f in $R/$5/$rn/model_1499.pt $R/$5/*_$rn/model_1499.pt; do [ -f "$f" ] && return 0; done; return 1; }

# ---- test groups: name task experiment-dirs output-file-stem
TGROUPS="gru_estpos"
gtask() { echo $EP; }
gexps() { echo sar_arena12estpos_gru_ppo sar_arena12estpos_gru_dualclip_lamsched; }
gneed() { echo 10; }
gruns() { local x; for x in $(gexps $1); do ls -d $R/$x/*_s[1-5]; done; }
group_trained() { local x k=0; for x in $(gexps $1); do k=$((k + $(ls $R/$x/*_s[1-5]/model_1499.pt 2>/dev/null | wc -l))); done; [ $k -ge $(gneed $1) ]; }
read -r CONDS < <(python3 -c "
import sys; sys.path.insert(0, 'scripts/uav_research')
from evaluate_conditions import TIER_CONDITIONS as T, ARENA15_CONDITIONS as A
print(' '.join(list(T) + list(A)))")
EQ=$E/test_jobs.txt; : > $EQ
for g in $TGROUPS; do for c in $CONDS; do echo "$g $c" >> $EQ; done; done
NE=$(wc -l < $EQ)
out_of() { echo $E/testseed6/$2/$1.csv; }
test_done() { local f=$(out_of $1 $2); [ -f $f ] && [ $(grep -c . $f) -ge $(( $(gneed $1) + 1 )) ]; }

if [ -n "$DRY" ]; then
  echo "training: $NT jobs, done $(while read t a b s x; do train_done $t $a $b $s $x && echo x; done < $TQ | wc -l)"
  head -3 $TQ; echo ...; tail -1 $TQ
  echo "tests: $NE jobs ($(echo $CONDS | wc -w) conditions x 1 group), done $(while read g c; do test_done $g $c && echo x; done < $EQ | wc -l)"
  for g in $TGROUPS; do echo "  $g: task $(gtask $g), trained $(group_trained $g && echo yes || echo no)"; done
  exit 0
fi

exec 8> $E/.launcher.lock
flock -n 8 || { echo "another launcher is already running"; exit 0; }
source scripts/uav_research/launcher_env.sh  # Python environment, GPUS, memory caps
unset DISPLAY
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $E/launcher.log; }
mem_ok() { while [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt 6 ]; do sleep 30; done; }
take() {  # take <counter>: atomically take the next index of a queue
  ( flock 9; i=$(cat $E/.next_$1); echo $((i + 1)) > $E/.next_$1; echo $i ) 9> $E/.lock_$1
}
start_gate() { # start_gate <GB of GPU memory>: one start at a time, >= 120 s apart, with RAM available, on the GPU with
  # room. GPU memory is booked per job (measured peaks incl. CUDA context: GTrXL 6.8, FS120 MLP 9.7, GRU/LSTM 3.8,
  # test ~3) in $E/.gpu_jobs (gpu need pid; dead pids drop out), so two FS120 runs (2 x 9.7 GB) never share a 20 GB
  # GPU. nvidia-smi free memory is only a sanity check (>= 2 GB): PyTorch's cache grows into whatever is free (one
  # GTrXL alone holds ~12 GB, two on one GPU hold ~11 + ~8 GB), so free memory understates the room. Sets GPU.
  local need=$1 g best free booked room
  exec 7> $E/.lock_start; flock 7; mem_ok
  while true; do
    touch $E/.gpu_jobs
    awk '{print}' $E/.gpu_jobs | while read a b p; do kill -0 $p 2>/dev/null && echo "$a $b $p"; done > $E/.gpu_jobs.tmp
    mv $E/.gpu_jobs.tmp $E/.gpu_jobs
    best=""; room=-1
    for g in $GPUS; do
      booked=$(awk -v g=$g '$1==g{s+=$2} END{print s+0}' $E/.gpu_jobs)
      free=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print $1/1024}')
      if awk -v b=$booked -v n=$need -v f=$free -v G=${GPU_MEM_GB:-19.0} 'BEGIN{exit !(b + n <= G && f >= 2.0)}'; then
        local r=$(awk -v b=$booked -v G=${GPU_MEM_GB:-19.0} 'BEGIN{print G - b}')
        if awk -v r=$r -v m=$room 'BEGIN{exit !(r > m)}'; then best=$g; room=$r; fi
      fi
    done
    [ -n "$best" ] && { GPU=$best; return; }
    sleep 60
  done
}
book() { echo "$GPU $1 $2" >> $E/.gpu_jobs; }  # book <GB> <pid>
need_train() { case $1 in mamba) echo 15.0;; xlstm) echo 9.4;; *) echo 3.8;; esac; }
fix_header() {
  local f=$1
  [ -f $f ] || return
  if [ ! -s $f ]; then rm -f $f; return; fi
  if ! head -1 $f | grep -q '^run_dir,'; then
    local h=$(head -1 logs/eval/test_main/testseed6/t_easy01/mlp.csv)
    { echo "$h"; cat $f; } > $f.tmp && mv $f.tmp $f
  fi
}
train_job() {  # lane line
  local task l2 l1 s x need; read task l2 l1 s x <<< "$2"
  train_done $task $l2 $l1 $s $x && return
  if pgrep -f -- "--run_name $(run_name $task $l2 $l1 $s) " > /dev/null; then  # still running from an earlier launcher:
    # this lane takes it over (waits for it), so the number of concurrent jobs stays at the lane count
    log "train $l2 $l1 s$s is already running; lane waits for it"
    while pgrep -f -- "--run_name $(run_name $task $l2 $l1 $s) " > /dev/null; do sleep 60; done
    log "end train $l2 $l1 s$s (earlier launcher) done=$(train_done $task $l2 $l1 $s $x && echo yes || echo no)"
    return
  fi
  need=$(need_train $l2 $task); start_gate $need; local gpu=$GPU
  log "start train $l2 $l1 s$s ($task) gpu$gpu"
  local frac=""; [ $l2 = mamba ] && frac=0.72  # caching-allocator cap as in the grid (scheduler.py)
  UAV_GPU_MEM_FRACTION=$frac PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python scripts/uav_research/run_grid.py --tasks $task --l2 $l2 --l1 $l1 --seeds $s --gpus $gpu \
    --allow-dirty --allow-concurrent --min-free-gb 6 --start-gap 5 >> $E/train_${l2}_${l1}_s$s.out 2>&1 7>&- 8>&- &
  local pid=$!; book $need $pid
  sleep 120; flock -u 7
  wait $pid; log "end train $l2 $l1 s$s exit $? done=$(train_done $task $l2 $l1 $s $x && echo yes || echo no)"
}
test_job() {  # lane group condition
  local g=$2 c=$3 out
  out=$(out_of $g $c); fix_header $out
  test_done $g $c && return
  start_gate 3.5; local gpu=$GPU; mkdir -p $E/testseed6/$c
  log "start test $g $c gpu$gpu"
  CUDA_VISIBLE_DEVICES=$gpu systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 -p RuntimeMaxSec=7200 \
    ./isaaclab.sh -p scripts/uav_research/evaluate_sar.py --task $(gtask $g) --condition $c \
    --set altitude_limit=4.9 altitude_limit_gain=2.0 --num_envs 512 --seed 6 --runs $(gruns $g) \
    --checkpoint model_1499.pt --out $out --per_episode $E/testseed6/episodes --headless >> ${out%.csv}.log 2>&1 7>&- 8>&- &
  local pid=$!; book 3.5 $pid
  sleep 120; flock -u 7
  wait $pid; log "end test $g $c exit $?"
}
trainings_left() { local t a b s x k=0; while read t a b s x; do train_done $t $a $b $s $x || k=$((k + 1)); done < $TQ; echo $k; }
tests_left() { local g c k=0; while read g c; do test_done $g $c || k=$((k + 1)); done < $EQ; echo $k; }
lane() {  # index (unused) test_only; the GPU is chosen per job by start_gate
  local k=$1 gpu=$2 only=$3 i g c
  exec 8>&-  # only the main launcher holds the launcher lock (a lane's sleep must not keep it after a stop)
  if [ "$only" != 1 ]; then
    while i=$(take train); [ $i -lt $NT ]; do train_job $gpu "$(sed -n "$((i + 1))p" $TQ)"; done
  else
    while [ $(pgrep -fc "reinforcement_learning/rsl_rl/train.py") -gt 0 ] || [ $(cat $E/.next_train) -lt $NT ]; do sleep 300; done
  fi
  while i=$(take test); [ $i -lt $NE ]; do
    read g c < <(sed -n "$((i + 1))p" $EQ)
    while ! group_trained $g; do  # wait for this group's runs; give up if no training is running any more
      [ $(pgrep -fc "reinforcement_learning/rsl_rl/train.py") -eq 0 ] && [ $(cat $E/.next_train) -ge $NT ] && \
        ! group_trained $g && { log "lane $k: $g not fully trained and no training running; skip $c this pass"; continue 2; }
      sleep 300
    done
    test_job $gpu $g $c
  done
}
WDLOG=logs/eval/test_without_limit/ram_watchdog.log
pgrep -f ram_watchdog.sh > /dev/null || { setsid nohup bash scripts/uav_research/ram_watchdog.sh $WDLOG 3 \
  > /dev/null 2>&1 < /dev/null 8>&- & log "started RAM watchdog"; }
for pass in 1 2 3; do
  lt=$(trainings_left); le=$(tests_left)
  [ $lt -eq 0 ] && [ $le -eq 0 ] && break
  echo 0 > $E/.next_train; echo 0 > $E/.next_test
  log "pass $pass: $lt of $NT training runs and $le of $NE test jobs to do"
  PIDS=()
  for k in 0 1 2 3; do lane $k $(gpu_of $k) 0 & PIDS+=($!); sleep 5; done
  lane 4 0 1 & PIDS+=($!)
  wait "${PIDS[@]}"
done
lt=$(trainings_left); le=$(tests_left)
if [ $lt -eq 0 ] && [ $le -eq 0 ]; then log "all control set 4 training and tests done"
else log "finished 3 passes: $lt training runs and $le test jobs still incomplete (see $E/*.out, testseed6/<cond>/*.log)"; fi
