#!/bin/bash
# The authors' packaging script, included for transparency: it builds this repository from the authors' Isaac Lab tree
# and needs files that are not part of the repository (github_README.md, github_install.sh, github_LICENSE, github_media/).
# GitHub repository of the paper (memory networks x PPO modification): only the authors' own files, at their Isaac Lab
# paths, so that users copy them into a clone of Isaac Lab (commit 3d493f8a40c2e029d629b56fd1d45852563c34c9). Isaac Lab
# itself is not included.
#   bash scripts/uav_research/make_github_package.sh <new folder>
# Contents: scripts/reinforcement_learning/rsl_rl (our PPO, networks and runner, with Isaac Lab's train.py and play.py
# modified and the unchanged cli_args.py left out), the scripts of scripts/uav_research that the paper uses, the task
# folders uav_sar and uav_rl_common, LICENSE (github_LICENSE: BSD-3 of Isaac Lab with the authors' copyright line added), README.md (github_README.md), ENVIRONMENT.md
# (github_ENVIRONMENT.md), install.sh (github_install.sh), isaaclab_env.sh (github_isaaclab_env.sh) and the
# demo videos and stills of the README in media/ (github_media/).
set -e
OUT=$(realpath -m "${1:?usage: make_github_package.sh <new folder>}")
cd "$(dirname "$0")/../.."
[ -e "$OUT" ] && { echo "$OUT exists, choose a new folder"; exit 1; }
U=scripts/uav_research
SCRIPTS="add_controls_episodes_videos.sh analyse_controls.py analyse_limiter_retest.py \
  blender_flight_video.py blender_people.py blender_warehouse_video.py check_grid_videos.py \
  check_replay_kl.py compose_flight_video.py evaluate_baselines.py evaluate_conditions.py \
  evaluate_sar.py export_flight.py make_arena12_episodes_videos.sh make_arena12_figures.py \
  make_fig1_combined.py make_flight_paths_figure.py make_schematic_figures.py make_tier_conditions.py \
  make_training_videos.sh make_blender_videos.sh fetch_blender_assets.py launcher_env.sh run_probe.sh \
  paper_numbers_arena12.py plot_episodes.py probe_memory.py ram_watchdog.sh record_episodes.py \
  record_fig1_frame.py record_versions.sh record_video.py render_closeup.py \
  reproduce_arena12_paper.sh controls_numbers_1.py controls_numbers_2.py controls_numbers_3.py \
  controls_numbers_4.py controls_numbers_5.py run_batch.sh run_fig1_isaac.sh run_grid.py run_limiter_components.sh \
  run_limiter_retest.sh run_limiter_controls_bc.sh run_controls_abc.sh run_controls_2.sh \
  run_controls_3.sh run_controls_4.sh sar_baselines.py scheduler.py select_arena15_conditions.py \
  status.sh status_controls_abc.sh
  make_zenodo_package.py make_github_package.sh requirements_figures.txt"
mkdir -p "$OUT/$U"
for f in $SCRIPTS; do cp -p "$U/$f" "$OUT/$U/"; done
for d in scripts/reinforcement_learning/rsl_rl source/isaaclab_tasks/isaaclab_tasks/direct/uav_sar \
         source/isaaclab_tasks/isaaclab_tasks/direct/uav_rl_common; do
  (find "$d" -type f ! -path '*__pycache__*' ! -name '*.pyc' ! -name '*.tmp*' ! -name cli_args.py | while read -r f; do
     mkdir -p "$OUT/$(dirname "$f")"; cp -p "$f" "$OUT/$f"; done)
done
cp $U/github_LICENSE "$OUT/LICENSE"
cp $U/github_README.md "$OUT/README.md"
cp $U/github_ENVIRONMENT.md "$OUT/ENVIRONMENT.md"
cp $U/github_install.sh "$OUT/install.sh" && chmod 755 "$OUT/install.sh"
cp $U/github_isaaclab_env.sh "$OUT/isaaclab_env.sh"
mkdir -p "$OUT/media" && cp -p $U/github_media/* "$OUT/media/"
printf '%s\n' "# data from Zenodo and everything the scripts write" "logs/" "outputs/" "__pycache__/" "*.pyc" \
  "*.pt" ".venv/" > "$OUT/.gitignore"
echo "$(find "$OUT" -type f | wc -l) files, $(du -sh "$OUT" | cut -f1) in $OUT"
