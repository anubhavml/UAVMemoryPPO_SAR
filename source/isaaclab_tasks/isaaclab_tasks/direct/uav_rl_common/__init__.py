# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared pieces for the UAV tasks (quadcopter navigation, UAV SAR).

* :mod:`.rsl_rl_grid_cfg` — the L1 (PPO modification) x L2 (memory) agent-config grid, defined once
  so every task and every cell shares the same hyperparameters.
* :mod:`.obs_history` — observation delay and frame stacking for direct-workflow envs.
"""
