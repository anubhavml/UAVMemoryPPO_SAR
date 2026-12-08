# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""UAV search-and-rescue POMDP (direct workflow).

    train.py --task Isaac-UAV-SAR-Direct-v0 --agent rsl_rl_<l2>_<l1>_cfg_entry_point

l2 in {mlp, lstm, gru, gtrxl, xlstm, mamba}; l1 in {ppo, dualclip, lamsched, dualclip_lamsched}.
Isaac-UAV-SAR-FS8-Direct-v0 stacks 8 frames (memoryless-optimality check with the mlp cells).
Isaac-UAV-SAR-PrivPos-Direct-v0 / -PrivState- add the true position / the full hidden state to the observation:
privileged ceilings for the mlp cells (floor = mlp on the normal observation).
Isaac-UAV-SAR-Outdoor{300,500,700}-Direct-v0: outdoor large-area variant (uav_sar_outdoor_env.py).
Isaac-UAV-SAR-Indoor15[-FS8|-PrivPos|-PrivState]-Direct-v0: damaged indoor building, 15 x 15 m, 2-3 rooms
(uav_sar_indoor_env.py; Paper 1 task v2).
Isaac-UAV-SAR-Arena12-Direct-v0: the 12 m task with the indoor localisation (irregular fixes + blackouts) and the
96-step rollouts x 1500 iterations (rsl_rl_arena12_cfg.py); final shared-outer-model networks (rerun).
"""

import gymnasium as gym

from . import agents
from .agents.rsl_rl_grid_cfg import ENTRY_POINTS
from .agents.rsl_rl_arena12_cfg import ENTRY_POINTS as ARENA12_ENTRY_POINTS
from .agents.rsl_rl_indoor_cfg import ENTRY_POINTS as INDOOR_ENTRY_POINTS

_GRID = f"{agents.__name__}.rsl_rl_grid_cfg"

for _task_id, _env_cfg in (
    ("Isaac-UAV-SAR-Direct-v0", "UavSarEnvCfg"),
    ("Isaac-UAV-SAR-FS8-Direct-v0", "UavSarFS8EnvCfg"),
    ("Isaac-UAV-SAR-PrivPos-Direct-v0", "UavSarPrivPosEnvCfg"),
    ("Isaac-UAV-SAR-PrivState-Direct-v0", "UavSarPrivStateEnvCfg"),
):
    gym.register(
        id=_task_id,
        entry_point=f"{__name__}.uav_sar_env:UavSarEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.uav_sar_env:{_env_cfg}",
            "rsl_rl_cfg_entry_point": f"{_GRID}:mlp_ppo",
            **ENTRY_POINTS,
        },
    )

# outdoor large-area variant: DEXI / X500 class, 2 Hz decisions, SBAS GNSS, 36-sector lidar,
# random obstacle count and heights, one battery with autopilot return-to-home. Arena 300 / 500 / 700 m.
for _size in (300, 500, 700):
    gym.register(
        id=f"Isaac-UAV-SAR-Outdoor{_size}-Direct-v0",
        entry_point=f"{__name__}.uav_sar_outdoor_env:UavSarOutdoorEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.uav_sar_outdoor_env:UavSarOutdoor{_size}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{_GRID}:mlp_ppo",
            **ENTRY_POINTS,
        },
    )

# damaged indoor building, 15 x 15 m
for _task_id, _env_cfg in (
    ("Isaac-UAV-SAR-Indoor15-Direct-v0", "UavSarIndoorEnvCfg"),
    ("Isaac-UAV-SAR-Indoor15-FS8-Direct-v0", "UavSarIndoorFS8EnvCfg"),
    ("Isaac-UAV-SAR-Indoor15-PrivPos-Direct-v0", "UavSarIndoorPrivPosEnvCfg"),
    ("Isaac-UAV-SAR-Indoor15-PrivState-Direct-v0", "UavSarIndoorPrivStateEnvCfg"),
):
    gym.register(
        id=_task_id,
        entry_point=f"{__name__}.uav_sar_indoor_env:UavSarIndoorEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.uav_sar_indoor_env:{_env_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_indoor_cfg:mlp_ppo",
            **INDOOR_ENTRY_POINTS,  # 96-step rollouts x 750 iterations (same data as 48 x 1500)
        },
    )

# 12 m arena with the indoor localisation and training length (rerun with the final networks)
gym.register(
    id="Isaac-UAV-SAR-Arena12-Direct-v0",
    entry_point=f"{__name__}.uav_sar_env:UavSarEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.uav_sar_env:UavSarArena12EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_arena12_cfg:mlp_ppo",
        **ARENA12_ENTRY_POINTS,  # 96-step rollouts x 1500 iterations, entropy 0.005 (= 12 m settings otherwise)
    },
)

# control: the Arena12 task plus the true position in the observation (mlp cells). Launch with
# agent.experiment_name=sar_arena12privpos_<l2>_<l1> (run_grid maps this task to that name).
gym.register(
    id="Isaac-UAV-SAR-Arena12-PrivPos-Direct-v0",
    entry_point=f"{__name__}.uav_sar_env:UavSarEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.uav_sar_env:UavSarArena12PrivPosEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_arena12_cfg:mlp_ppo",
        **ARENA12_ENTRY_POINTS,
    },
)

# Control set 1: the Arena12 task with 120 stacked observations (6 s) for a frame-stacked memoryless MLP
# (mlp cells). run_grid maps this task to agent.experiment_name=sar_arena12fs120_<l2>_<l1>.
gym.register(
    id="Isaac-UAV-SAR-Arena12-FS120-Direct-v0",
    entry_point=f"{__name__}.uav_sar_env:UavSarEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.uav_sar_env:UavSarArena12FS120EnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_arena12_cfg:mlp_ppo",
        **ARENA12_ENTRY_POINTS,
    },
)

# Control set 3: the Arena12 task plus the estimate of a simple onboard position estimator (last fix +
# integrated noisy velocity), a deployable memoryless control (mlp cells). run_grid maps this task to
# agent.experiment_name=sar_arena12estpos_<l2>_<l1>.
gym.register(
    id="Isaac-UAV-SAR-Arena12-EstPos-Direct-v0",
    entry_point=f"{__name__}.uav_sar_env:UavSarEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.uav_sar_env:UavSarArena12EstPosEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_arena12_cfg:mlp_ppo",
        **ARENA12_ENTRY_POINTS,
    },
)

# random-battery pilot: the Arena12 task with the battery endurance drawn per episode from 50-360 s.
# Launch with agent.experiment_name=sar_arena12randbat_<l2>_<l1> (run_grid would map this task to sar_arena12_*);
# test the policies on Isaac-UAV-SAR-Arena12-Direct-v0, where the test condition sets the battery.
gym.register(
    id="Isaac-UAV-SAR-Arena12-RandBattery-Direct-v0",
    entry_point=f"{__name__}.uav_sar_env:UavSarEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.uav_sar_env:UavSarArena12RandBatteryEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_arena12_cfg:mlp_ppo",
        **ARENA12_ENTRY_POINTS,
    },
)
