# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""L1 x L2 agent configs for the UAV SAR task.

One factory per cell, e.g. ``gru_lamsched``; see isaaclab_tasks.direct.uav_rl_common.rsl_rl_grid_cfg.
A small entropy bonus is used for all cells because the search reward is sparse.
"""

from isaaclab_tasks.direct.uav_rl_common.rsl_rl_grid_cfg import define_grid

ENTRY_POINTS = define_grid(
    globals(),
    "uav_sar",
    num_steps_per_env=48,
    max_iterations=1500,
    alg_overrides={"entropy_coef": 0.005},
)
