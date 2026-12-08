#!/bin/bash
# Training-progress videos: the 12 grid policies of the test videos (6 networks x PPO / DC-lambda, each the seed
# closest to its cell median) replayed at saved checkpoints of their training run (iterations 0, 100, 250, 500,
# 1000, 1499) on the training mission t_easy01, under the training setting (no test-time altitude limit), on the
# same layout as the t_easy01 test video. Two modes:
#   mean     deterministic mean action, as in testing (what the policy had learned by that iteration)
#   sampled  actions sampled from the policy distribution, as the policy flew during training
# Per mode and policy <D>/<mode>/<cell>/: one MP4 per checkpoint and grid.mp4 (2 x 3, one panel per checkpoint).
# These are replays of saved checkpoints in a 16-environment scene, not recordings of the 4096-environment training.
# Needs the intermediate checkpoints model_<k>.pt of the 12 runs (from training, or from training_videos.zip together
# with trained_policies.zip in the data record). <D>/checkpoints.txt lists the checkpoint file of each panel.
# Sequential, one simulation at a time, RAM-capped. Resumable: finished policies (grid.mp4 present) are skipped.
#   setsid nohup bash scripts/uav_research/make_training_videos.sh [out_dir] > run.out 2>&1 < /dev/null &
cd "$(dirname "$0")/../.."
D=${1:-logs/analysis/training_videos}
mkdir -p $D
exec 8> $D/.launcher.lock
flock -n 8 || { echo "another launcher is already running"; exit 0; }
source scripts/uav_research/launcher_env.sh  # Python environment, GPUS, memory caps
unset DISPLAY
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
R=logs/rsl_rl
TASK=Isaac-UAV-SAR-Arena12-Direct-v0
COND=t_easy01
# the filmed layout of the t_easy01 test video: second entry of episodes_videos/t_easy01/layouts.txt (2 in the published data)
LAYOUT=${LAYOUT:-$(awk '{print $2}' logs/analysis/episodes_videos/t_easy01/layouts.txt 2>/dev/null || echo 2)}
ITERS="0 100 250 500 1000 1499"
GPU=${GPU:-$(gpu_of 0)}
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
name() { local n=${1%_*} v=${1##*_}; [ $v = ppo ] && echo "${NET[$n]}, PPO" || echo "${NET[$n]}, DC-λ"; }
# checkpoint file of iteration $2 of run $1: the run folder, or an earlier part of a resumed run in _resumed_parts
ckpt() {
  local run=$1 k=$2 exp seed f
  [ -f "$run/model_$k.pt" ] && { echo "$run/model_$k.pt"; return; }
  exp=$(basename "$(dirname "$run")"); seed=${run##*_s}
  f=$(ls -d "$R/_resumed_parts/$exp"/*_s${seed}* 2>/dev/null | while read -r p; do
        [ -f "$p/model_$k.pt" ] && echo "$p/model_$k.pt"; done | tail -1)
  [ -n "$f" ] && echo "$f"
}
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $D/launcher.log; }
run() { systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 -p RuntimeMaxSec=5400 "$@"; }
mem_ok() { while [ $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) -lt 14 ]; do sleep 30; done; }

for k in $ORDER; do for it in $ITERS; do echo "$k $it $(ckpt "${RUN[$k]}" $it)"; done; done > $D/checkpoints.txt
log "start: modes mean sampled, $(echo $ORDER | wc -w) policies, iterations $ITERS, $COND layout $LAYOUT, gpu $GPU"
for mode in mean sampled; do
  flag=""; [ $mode = sampled ] && flag="--stochastic"
  for k in $ORDER; do
    O=$D/$mode/$k
    [ -f $O/grid.mp4 ] && continue
    A=(); for it in $ITERS; do
      f=$(ckpt "${RUN[$k]}" $it)
      [ -n "$f" ] || { log "$k iteration $it: checkpoint missing"; continue; }
      A+=("$(name $k), iteration $it@$f")
    done
    mkdir -p $O
    for attempt in 1 2; do
      mem_ok; log "$mode $k (${#A[@]} checkpoints) attempt $attempt"
      CUDA_VISIBLE_DEVICES=$GPU run ./isaaclab.sh -p scripts/uav_research/record_video.py --task $TASK --condition $COND \
        --num_envs 16 --seed 4242 --layout $LAYOUT --speed 2 $flag --out $O --agents "${A[@]}" --headless \
        --enable_cameras > $O/video.log 2>&1
      rc=$?; log "$mode $k exit $rc"
      [ -f $O/grid.mp4 ] && break
    done
  done
done
log "done: $(ls $D/*/*/grid.mp4 2>/dev/null | wc -l) grid videos"
