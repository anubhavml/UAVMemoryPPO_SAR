#!/bin/bash
# Linear memory probe of control set 3 (probe_memory.py) on the 60 policies of the main comparison (6 networks x PPO /
# DC-lambda x seeds 1-5), nominal condition, 800 steps, without the test-time altitude limit, with the defaults of
# probe_memory.py (256 layouts, test seed 6). This is the run behind logs/eval/test_controls_3/probe/probe_nominal.csv,
# which controls_numbers_3.py reads (60 rows). Resumable: policies already in the CSV are skipped, up to 2 attempts.
# Needs the 60 trained policies (own training or trained_policies.zip). One GPU, about 1 h.
#   bash scripts/uav_research/run_probe.sh            (GPUS="1" selects another GPU)
cd "$(dirname "$0")/../.."
source scripts/uav_research/launcher_env.sh  # Python environment, GPUS, memory caps
unset DISPLAY
E=logs/eval/test_controls_3/probe
mkdir -p $E
RUNS=$(for n in mlp gru lstm gtrxl xlstm mamba; do for v in ppo dualclip_lamsched; do
  ls -d logs/rsl_rl/sar_arena12_${n}_${v}/*_s[1-5]; done; done)
[ $(echo $RUNS | wc -w) -eq 60 ] || echo "warning: found $(echo $RUNS | wc -w) policies instead of 60" >&2
rows() { [ -f $E/probe_nominal.csv ] && echo $(($(grep -c . $E/probe_nominal.csv) - 1)) || echo 0; }
for try in 1 2; do
  [ $(rows) -ge 60 ] && break
  CUDA_VISIBLE_DEVICES=$(gpu_of 0) systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 -p RuntimeMaxSec=10800 \
    ./isaaclab.sh -p scripts/uav_research/probe_memory.py --task Isaac-UAV-SAR-Arena12-Direct-v0 --condition nominal \
    --runs $RUNS --steps 800 --out $E/probe_nominal.csv --headless >> $E/probe_nominal.log 2>&1
done
echo "probe: $(rows) of 60 policies in $E/probe_nominal.csv"
