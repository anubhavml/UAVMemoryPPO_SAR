#!/bin/bash
# Start / resume / stop the 12 m arena grid (run from anywhere):
#   bash scripts/uav_research/run_batch.sh <what>
#     mlp lstm gru gtrxl xlstm mamba   one or more networks: 4 PPO versions x seeds 1-5 each, then their 40 tests
#     memory                           = lstm gru gtrxl xlstm mamba
#     all                              = all six networks
#     resume                           restart everything requested before (after a stop / reboot / power cut)
#     arena15                          same as resume: runs the 15 m arena tests (6 conditions) of the requested networks
#     controls                         mechanism controls (scheduler.CONTROLS: noise floor 0.5 for GRU/LSTM/MLP, noise cap
#                                      1.0 for MLP "both"), seeds 1-5, then their 40 + 6 tests
#     baselines                        classical baselines (lawnmower, belief, privileged lawnmower) on the 40 + 6 conditions
#     stop                             stop the scheduler, every run and test, and the RAM watchdog (checkpoints and
#                                      finished results stay; "resume" continues). "stop --list" only previews.
# Requests add to one list (logs/eval/test_without_limit/scheduler/requested.txt) handled by ONE scheduler
# (scheduler.py): GPU-safe placement (Mamba / xLSTM never share a GPU), max 4 jobs, resume from checkpoints, retries,
# tests after each network's training. Requesting a network that is already requested or done is harmless.
# Messages: logs/eval/test_without_limit/scheduler.out (appended).  Status: scripts/uav_research/status.sh
cd "$(dirname "$0")/../.."
E=logs/eval/test_without_limit
STATE=$E/scheduler
NETS="mlp lstm gru gtrxl xlstm mamba"
mkdir -p $STATE
usage() { echo "usage: run_batch.sh <network ...> | memory | all | controls | baselines | resume | stop [--list]"
          echo "       networks: $NETS"; exit 1; }
scheduler_running() { pgrep -f "^python scripts/uav_research/scheduler.py$" > /dev/null; }
start_scheduler() {
    if scheduler_running; then echo "scheduler already running; it picks up the request within ~20 s"; return; fi
    source scripts/uav_research/launcher_env.sh  # Python environment, GPUS (exported to scheduler.py), memory caps
    export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6" TORCHINDUCTOR_COMPILE_THREADS=1 \
           PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    pgrep -f "^bash scripts/uav_research/ram_watchdog.sh" > /dev/null || \
        setsid nohup bash scripts/uav_research/ram_watchdog.sh $E/ram_watchdog.log 3 < /dev/null > /dev/null 2>&1 &
    bash scripts/uav_research/record_versions.sh > /dev/null 2>&1  # ENVIRONMENT_LOCK.md for this batch
    echo "=== $(date -Iseconds) run_batch.sh: scheduler start" >> $E/scheduler.out
    setsid nohup flock -n $STATE/.lock python scripts/uav_research/scheduler.py >> $E/scheduler.out 2>&1 < /dev/null &
    sleep 3
    scheduler_running && echo "scheduler started (messages: $E/scheduler.out)" \
                      || echo "scheduler did not start: see $E/scheduler.out"
}

[ $# -ge 1 ] || usage
case "$1" in
stop)
    procs() {  # pid + description of every experiment process (never this shell)
        for p in $(pgrep -f "scripts/uav_research/(scheduler.py|arena12_|arena15_|indoor_)|ram_watchdog.sh|run_grid.py|evaluate_sar.py|evaluate_baselines.py|rsl_rl/train.py|flock -n $E"); do
            { [ "$p" = "$$" ] || [ "$p" = "$PPID" ]; } && continue
            exe=$(readlink /proc/$p/exe 2>/dev/null); cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
            case "$exe" in */python3*|*/bash|*/flock) ;; *) continue ;; esac
            [[ "$cmd" == *"run_batch.sh"* ]] && continue
            echo "$p $(echo "$cmd" | grep -o 'run_name [^ ]*\|condition [^ ]*\|scheduler.py\|scripts/uav_research/[a-z0-9_]*\.sh\|run_grid.py\|flock' | head -1)"
        done
    }
    list=$(procs)
    [ -z "$list" ] && { echo "nothing is running"; exit 0; }
    echo "$list" | sed 's/^/  /'
    [ "${2:-}" = --list ] && { echo "(--list: nothing stopped)"; exit 0; }
    # controllers first (nothing may start a new job), then jobs, then the watchdog
    for pat in "flock" "scheduler.py\|\.sh" "run_grid.py" "run_name\|condition"; do
        for p in $(echo "$list" | grep "$pat" | cut -d' ' -f1); do kill -9 $p 2>/dev/null; done
    done
    for p in $(pgrep -f "ram_watchdog.sh"); do [[ $(readlink /proc/$p/exe 2>/dev/null) == */bash ]] && kill -9 $p 2>/dev/null; done
    echo "=== $(date -Iseconds) run_batch.sh stop" >> $E/scheduler.out
    sleep 3
    left=$(procs)
    [ -z "$left" ] && echo "stopped everything; continue later with: bash scripts/uav_research/run_batch.sh resume" \
                   || { echo "still running:"; echo "$left"; }
    ;;
resume)
    [ -s $STATE/requested.txt ] || { echo "nothing requested yet; start networks first, e.g. run_batch.sh mlp"; exit 0; }
    echo "requested so far: $(sort -u $STATE/requested.txt | tr '\n' ' ')"
    start_scheduler
    ;;
arena15)  # the 15 m tests are part of every network's test list (scheduler.py); this just (re)starts the scheduler
    [ -s $STATE/requested.txt ] || { echo "nothing requested yet; start networks first, e.g. run_batch.sh mlp"; exit 0; }
    start_scheduler
    ;;
*)
    add=""
    for a in "$@"; do
        case "$a" in
            memory) add="$add lstm gru gtrxl xlstm mamba" ;;
            all) add="$add $NETS" ;;
            mlp|lstm|gru|gtrxl|xlstm|mamba|controls|baselines) add="$add $a" ;;
            *) echo "unknown: $a"; usage ;;
        esac
    done
    for n in $add; do grep -qx "$n" $STATE/requested.txt 2>/dev/null || echo "$n" >> $STATE/requested.txt; done
    echo "requested: $(sort -u $STATE/requested.txt | tr '\n' ' ')"
    start_scheduler
    ;;
esac
