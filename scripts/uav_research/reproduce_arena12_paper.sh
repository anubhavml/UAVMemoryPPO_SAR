#!/bin/bash
# Reproduce the 12 m arena paper results (memory networks x PPO update rule). Run from the Isaac Lab root.
# Simulation only. The GPU steps (Isaac Lab, see README.md) take weeks in total and are started by hand, in this
# order; each launcher is resumable (re-run it after an interruption) and skips finished work, including policies
# and results unzipped from the data record. GPUS="0 1" selects the GPUs (default: all).
#
# 1. Training and the first test (without the altitude limit) of the main grid: 6 networks x 4 PPO versions x
#    seeds 1-5 = 120 runs, then 40 + 6 tests -> logs/eval/test_without_limit/testseed6/
#      bash scripts/uav_research/run_batch.sh all
#    Noise floor (MLP, GRU, LSTM) and noise cap (MLP) under the same protocol, 20 runs -> testseed6_controls/
#      bash scripts/uav_research/run_batch.sh controls
# 2. Main test with the flight-controller altitude limit (4.9 m, gain 2/s) of the 60 PPO and DC-lambda policies
#    -> logs/eval/test_main/testseed6/<condition>/<network>.csv (276 jobs, ~16 h on 2 GPUs)
#      setsid nohup bash scripts/uav_research/run_limiter_retest.sh > logs/eval/test_main/run.out 2>&1 < /dev/null &
# 3. Controls A-C with the altitude limit (same folder): re-test of dual-clip only / lambda schedule only and of the
#    noise controls, then train and test B (parameter-matched MLP) and C (MLP given the true position), 20 runs
#      setsid nohup bash scripts/uav_research/run_controls_abc.sh > logs/eval/test_main/run_controls_abc.out 2>&1 < /dev/null &
# 4. Later control sets, each training + test -> logs/eval/test_controls_<k>/testseed6/
#      set 2: run_controls_2.sh (GTrXL noise floor, floor at PPO's learning rate, frame-stacked MLP D)   25 runs
#      set 3: run_controls_3.sh (estimator-fed MLP E, xLSTM / Mamba noise floor)                         20 runs
#             run_probe.sh (linear probe of the 60 main policies -> logs/eval/test_controls_3/probe/)
#      set 4: run_controls_4.sh (GRU given the estimate, GRU+E)                                           10 runs
#    In total 215 trained policies. Every test writes per-episode records to testseed6/episodes/.
# 5. Recorded episodes, maps, GIFs and Isaac Sim videos (12 + 4 policies x 46 conditions, ~7 h + ~6 h):
#      bash scripts/uav_research/make_arena12_episodes_videos.sh logs/analysis/episodes_videos
#      bash scripts/uav_research/add_controls_episodes_videos.sh logs/analysis/episodes_videos
# 6. Fig. 1 panel (a), Isaac Sim frame of one test episode with the Crazyflie drawn enlarged (~10 min):
#      bash scripts/uav_research/run_fig1_isaac.sh logs/analysis/fig1_frame
# 7. Optional videos, not used for any figure: training-progress replays (make_training_videos.sh) and Blender
#    re-renders of recorded flights (make_blender_videos.sh, needs Blender 4.5).
# 8. Figures and numbers (CPU, ~20 min): this script. It rebuilds every figure of the paper and the supplement from
#    the test CSVs, the TensorBoard logs, the recorded episodes of step 5 (EPI, default logs/analysis/episodes_videos)
#    and the Fig. 1 frame of step 6 (FIG1, default logs/analysis/fig1_frame), copies them under the names used in the
#    LaTeX sources into $OUT/paper_figures/, and writes every number quoted in the paper to $OUT/NUMBERS*.md:
#      make_arena12_figures.py, paper_numbers_arena12.py, controls_numbers_1-5.py (log-odds against every control,
#      GRU+E equivalence bound, learning rate under the noise floor, resumed runs, odometry-only conditions, failures
#      per second of flight, training diagnostics and final noise of the grid, model sizes and early learning rate)
# 9. Optional: python scripts/uav_research/make_zenodo_package.py <folder> packs the results as in the data record.
set -e
cd "$(dirname "$0")/../.."
# Python: the active one, which needs Python 3.11 with scripts/uav_research/requirements_figures.txt (a venv as in
# README section 1; install.sh does not install these packages). Only if it lacks them, the conda environment
# env_isaaclab is tried instead, which works only if these packages were added to it (the authors' setup).
if ! python -c "import rliable, cv2, pandas, scipy, tensorboard" 2>/dev/null && [ -f ~/miniconda3/etc/profile.d/conda.sh ]; then
  source ~/miniconda3/etc/profile.d/conda.sh && { conda activate env_isaaclab 2>/dev/null || true; }
fi
OUT="${1:-logs/analysis/paper_figures_check}"
EPI="${EPI:-logs/analysis/episodes_videos}"
FIG1="${FIG1:-logs/analysis/fig1_frame}"
python scripts/uav_research/make_arena12_figures.py --out "$OUT"
python scripts/uav_research/paper_numbers_arena12.py --tb "$OUT" --out "$OUT/NUMBERS.md"
python scripts/uav_research/controls_numbers_1.py --tb "$OUT" --out "$OUT/NUMBERS_controls_1.md"
python scripts/uav_research/controls_numbers_2.py --tb "$OUT" --out "$OUT/NUMBERS_controls_2.md"
python scripts/uav_research/controls_numbers_3.py --out "$OUT/NUMBERS_controls_3.md"
python scripts/uav_research/controls_numbers_4.py --out "$OUT/NUMBERS_controls_4.md"
python scripts/uav_research/controls_numbers_5.py --out "$OUT/NUMBERS_controls_5.md"
ABS_OUT="$(cd "$OUT" && pwd)"
(cd scripts/uav_research && python -c "import make_schematic_figures as m; m.fig_design('$ABS_OUT')")
python scripts/uav_research/make_flight_paths_figure.py --raw "$EPI/t_mod06/raw" --layout 0 --out "$OUT"
python scripts/uav_research/make_fig1_combined.py --frame "$FIG1/step0300_scale16.png" --state "$FIG1/step0300.json" \
  --gap_m 1.088 --out "$OUT/fig1"
for c in t_easy01 t_mod06 a15_mod06; do  # maps on the layouts filmed for the videos (layouts.txt), no animations
  mkdir -p "$OUT/maps/$c" && ln -sfn "$(cd "$EPI/$c" && pwd)/raw" "$OUT/maps/$c/raw" && cp "$EPI/$c/layouts.txt" "$OUT/maps/$c/"
  python scripts/uav_research/plot_episodes.py "$OUT/maps/$c" --keep-layouts --maps-only
done
P="$OUT/paper_figures"; mkdir -p "$P"
while read -r name src; do cp "$OUT/$src.pdf" "$P/$name.pdf"; done <<'MAP'
fig1_environment fig1/fig1_combined
fig2_learning_curves fig02_learning_curves
fig3_interaction fig06_interaction
fig4_components fig07_components
fig5_mechanism fig08_mechanism
fig6_flight_paths fig_flight_paths
figS01_study_design fig02_study_design
figS02_learning_all_versions figS7_learning_all_versions
figS03_rliable_iqm fig03_rliable_iqm
figS04_prob_improvement fig04_prob_improvement
figS05_tiers figS5_tiers
figS06_factors figS6_factors
figS07_performance_profiles fig05_performance_profiles
figS08_test_protocol figS1_test_protocol
figS09_interaction_per_condition figS2_per_condition
figS10_success_per_condition figS3_success_per_condition
figS11_mission_metrics figS4_mission_metrics
MAP
# supplementary maps: the third layout listed in layouts.txt of the recorded episodes (5, 10 and 11 in the published data)
for cf in t_easy01:figS12_maps_t_easy01 t_mod06:figS13_maps_t_mod06 a15_mod06:figS14_maps_a15_mod06; do
  c=${cf%%:*}; cp "$OUT/maps/$c/maps_layout$(awk '{print $3}' "$EPI/$c/layouts.txt").pdf" "$P/${cf#*:}.pdf"
done
echo "paper figures: $(ls "$P"/*.pdf | wc -l) files in $P"
