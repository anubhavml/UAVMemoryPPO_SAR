# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""L1 x L2 agent configs for the 12 m arena rerun (Isaac-UAV-SAR-Arena12-Direct-v0).

Same as rsl_rl_grid_cfg.py (every shared PPO setting, the shared outer model, equal-parameter cores, noise floor,
entropy 0.005) with 96-step rollouts (4.8 s training pieces, as indoors) and 1500 iterations: twice the experience of
the old 12 m grid (48 x 1500) and of the 750-iteration pilots, because the MLP baseline with the shared front end
was still improving at 750 iterations in every pilot (12 m and indoor). The lambda schedule spans the 1500 iterations.
"""

import os

from isaaclab_tasks.direct.uav_rl_common.rsl_rl_grid_cfg import define_grid

ENTRY_POINTS = define_grid(
    globals(),
    "uav_sar",
    num_steps_per_env=96,
    max_iterations=1500,
    alg_overrides={"entropy_coef": 0.005},
    # recorded median learning rate of each network under plain PPO (ppo_floor05_lrreplay arm)
    lr_replay_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "lr_replay_arena12"),
)
