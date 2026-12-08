#!/bin/bash
# Status of the control experiments A, B, C (read-only).  Run:  bash scripts/uav_research/status_controls_abc.sh
cd "$(dirname "$0")/../.."
D=logs/eval/test_main; R=logs/rsl_rl
ckpts() { ls $R/$1/*_s[1-5]/model_1499.pt 2>/dev/null | wc -l; }
tests() { local k=0 f; for f in $D/testseed6/*/$1.csv; do [ -f $f ] && [ $(grep -c . $f) -ge 11 ] && k=$((k + 1)); done; echo $k; }
date '+%d-%m %H:%M'
echo "A  re-test with altitude limit: $(grep -c ' end ' $D/launcher_components.log)/322 jobs done, $(grep -cE 'exit [1-9]' $D/launcher_components.log) failed"
echo "B  wider MLP     training: PPO $(ckpts sar_arena12_mlpwide_ppo)/5, DC-λ $(ckpts sar_arena12_mlpwide_dualclip_lamsched)/5 | tests $(tests mlpwide)/46 conditions"
echo "C  MLP + position training: PPO $(ckpts sar_arena12privpos_mlp_ppo)/5, DC-λ $(ckpts sar_arena12privpos_mlp_dualclip_lamsched)/5 | tests $(tests mlp_privpos)/46 conditions"
echo "running: $(pgrep -fc 'bin/python.*rsl_rl/train.py') trainings, $(pgrep -fc 'bin/python.*evaluate_sar.py') tests | orchestrator $(pgrep -f run_controls_abc.sh > /dev/null && echo alive || echo NOT running)"
echo "last step: $(tail -1 $D/controls_abc.log)"
echo "GPU: $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader | paste -sd' ') | RAM free: $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo) GB"
