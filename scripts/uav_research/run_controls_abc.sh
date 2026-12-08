#!/bin/bash
# Control experiments A, B, C in sequence. Resumable: re-run this script after any interruption (reboot);
# every step skips finished work. Simulation only.
#   A  re-test of the component and noise-control policies with the altitude limit   (run_limiter_components.sh)
#   B  train the parameter-matched MLP 'mlpwide', PPO and dual-clip + lambda-schedule, seeds 1-5   (10 runs)
#   C  train the MLP with the true position (Isaac-UAV-SAR-Arena12-PrivPos-Direct-v0), same cells     (10 runs)
#      B and C train side by side, 2 runs per GPU (4 at once; MLP-sized jobs, ~4.6 GB RAM each, RAM-gated starts)
#   then test B and C with the altitude limit on the 46 conditions                    (run_limiter_controls_bc.sh)
# Start (detached):
#   setsid nohup bash scripts/uav_research/run_controls_abc.sh \
#     > logs/eval/test_main/run_controls_abc.out 2>&1 < /dev/null &
# Progress: cat logs/eval/test_main/controls_abc.log
cd "$(dirname "$0")/../.."
D=logs/eval/test_main
exec 7> $D/.controls_abc.lock
flock -n 7 || { echo "another controls_abc orchestrator is already running"; exit 0; }
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $D/controls_abc.log; }
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}

# --- A
while pgrep -f "run_limiter_components.sh" > /dev/null; do sleep 120; done
log "A: launcher not running; (re)starting it to finish any remaining jobs"
bash scripts/uav_research/run_limiter_components.sh > $D/run_components_resume.out 2>&1
log "A: $(tail -1 $D/launcher_components.log)"

# --- B and C training
source scripts/uav_research/launcher_env.sh  # Python environment, GPUS, memory caps
unset DISPLAY
R=logs/rsl_rl
done_runs() {  # number of finished runs (final checkpoint present) of B and C
  ls $R/sar_arena12_mlpwide_{ppo,dualclip_lamsched}/*_s[1-5]/model_1499.pt \
     $R/sar_arena12privpos_mlp_{ppo,dualclip_lamsched}/*_s[1-5]/model_1499.pt 2>/dev/null | wc -l
}
for attempt in 1 2 3; do
  [ $(done_runs) -ge 20 ] && break
  log "B/C training attempt $attempt: $(done_runs)/20 runs finished"
  python scripts/uav_research/run_grid.py --tasks Isaac-UAV-SAR-Arena12-Direct-v0 --l2 mlpwide \
    --l1 ppo dualclip_lamsched --seeds 1 2 3 4 5 --gpus $GPUS --allow-dirty --allow-concurrent \
    > $D/train_mlpwide_$attempt.out 2>&1 &
  sleep 120
  python scripts/uav_research/run_grid.py --tasks Isaac-UAV-SAR-Arena12-PrivPos-Direct-v0 --l2 mlp \
    --l1 ppo dualclip_lamsched --seeds 1 2 3 4 5 --gpus $GPUS --allow-dirty --allow-concurrent \
    > $D/train_privpos_$attempt.out 2>&1 &
  wait
done
log "B/C training: $(done_runs)/20 runs finished"
[ $(done_runs) -ge 20 ] || { log "B/C training incomplete; stopping before tests (re-run this script)"; exit 1; }

# --- B and C tests
bash scripts/uav_research/run_limiter_controls_bc.sh > $D/run_controls_bc.out 2>&1
log "B/C tests: $(tail -1 $D/launcher_controls_bc.log)"
log "control A, B, C all done"
