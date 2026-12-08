# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""L1 x L2 agent configs for the indoor building task (Isaac-UAV-SAR-Indoor15-*).

Same as rsl_rl_grid_cfg.py (every shared PPO setting, heads, memories, noise floor) except the rollout length:
96 steps per env (4.8 s training pieces) instead of 48, with 750 iterations so the total experience is unchanged
(4096 x 96 x 750 = 4096 x 48 x 1500). Indoor diagnostics (seed 1): LSTM-PPO with 96-step pieces
reached success 0.35 vs 0.20 with 48-step pieces (MLP-PPO 0.19); the memory the building needs (rooms searched,
door positions) spans far more than 2.4 s, and the recurrent gradient only reaches back within one piece.
The lambda schedule (0.90 -> 0.98) runs over the 750 iterations.
"""

from isaaclab_tasks.direct.uav_rl_common.rsl_rl_grid_cfg import define_grid

ENTRY_POINTS = define_grid(
    globals(),
    "uav_sar",
    num_steps_per_env=96,
    max_iterations=750,
    alg_overrides={"entropy_coef": 0.005},
)
