# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""L1 x L2 agent-config grid.

L1 — PPO modification (switches on ModularPPO, scripts/reinforcement_learning/rsl_rl/algorithms):
    ppo                 all switches off (stock rsl_rl PPO + the shared noise floor MIN_NOISE_STD)
    dualclip            dual-clip surrogate, c = 1.5
    lamsched            GAE lambda linearly 0.90 -> 0.98 over training (memory-blind schedule)
    dualclip_lamsched   both (this is what the old "Adaptive" arm was)

Mechanism controls (CONTROL_ARMS; registered for every network, run only where requested):
    ppo_floor05             ppo with the noise floor raised to 0.5 (= median final noise std of the five memory
                            networks under dualclip_lamsched, 0.47): does "both" help memory by keeping exploration?
    dualclip_lamsched_cap1  both with the noise std capped at 1.0 (= init_noise_std): the MLP's std grows to 4-7
                            under "both"; does the MLP benefit once that is prevented?
    ppo_floor05_lrreplay    ppo_floor05 with the KL-adaptive learning rate replaced by the recorded median learning
                            rate of the same network under plain PPO (control set 1): the noise floor
                            alone, at PPO's step size (the adaptive rule raised the floor runs' learning rate)

L2 — memory:
    mlp, lstm, gru, gtrxl, xlstm, mamba
    (MLP + frame stacking is an ENV variant: use the *-FS8-* task ids with the mlp cell)

Everything except the switch under test is shared: front end, heads, core parameter budget, PPO hyperparameters,
rollout length. Change shared values HERE so no arm silently gets a different budget.

Each task registers every cell as an agent entry point, e.g.

    --agent rsl_rl_lstm_dualclip_cfg_entry_point

Hydra overrides still work for tuning sweeps, e.g. ``agent.algorithm.lam=0.97``.
"""

from __future__ import annotations

import os
from functools import partial

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoActorCriticRecurrentCfg,
    RslRlPpoAlgorithmCfg,
)

L1_ARMS = ("ppo", "dualclip", "lamsched", "dualclip_lamsched")
CONTROL_ARMS = {  # name -> (base L1 arm, algorithm overrides); see module docstring
    "ppo_floor05": ("ppo", {"min_noise_std": 0.5}),
    "dualclip_lamsched_cap1": ("dualclip_lamsched", {"max_noise_std": 1.0}),
    # lr_schedule_file is filled per network in make_runner_cfg (<lr_replay_dir>/<l2>_ppo_median_lr.npy)
    "ppo_floor05_lrreplay": ("ppo", {"min_noise_std": 0.5, "schedule": "fixed"}),
}
LR_REPLAY_ARMS = ("ppo_floor05_lrreplay",)
L2_ARMS = ("mlp", "lstm", "gru", "gtrxl", "xlstm", "mamba", "mlpwide")

# ── shared architecture sizes ─────────────────────────────────────────────────
HEAD_DIMS = [128, 128]
MEMORY_DIM = 128
MEMORY_LAYERS = 1
# GTrXL attends to the last GTRXL_WINDOW steps (20 Hz: 128 = 6.4 s). Earlier pilot runs not used in the article
# had 32 (1.6 s); all runs of the article use 128.
GTRXL_WINDOW = 128
# Mamba in the article: d_model 120 x expand 2 (CORE_SIZES below, sized to the LSTM core's weights); the core projects
# to 128 values, so every memory hands MEMORY_DIM values to the heads.

# ── shared outer model + equal-parameter cores (indoor design) ──────────────────────
# Every network: observation -> front end Linear(obs, 128) + ELU -> core -> 128 -> heads HEAD_DIMS. The MLP arm
# is the same network without a core (its first hidden layer IS the front end, hence FRONT_DIM + HEAD_DIMS).
# Cores follow the published equations (scripts/reinforcement_learning/rsl_rl/policies/memory_cores.py) and are
# sized to the trainable weights of a 128-unit LSTM core (132,096; rule P), incl. any projection to 128:
#   LSTM 128 (132,096)  GRU 140 (131,448)  GTrXL dim 68, 4 heads, window 128 (134,088)
#   Mamba d_model 120, d_state 16, expand 2 (134,648)  xLSTM[1:1] d 88, 4 heads (132,208)
# Earlier pilot runs not used in the article used the classes below marked "legacy"; all runs of the article use
# these weight-matched cores.
FRONT_DIM = 128
CORE_SIZES = dict(lstm=128, gru=140, gtrxl=68, mamba=120, xlstm=88)
# control: MLP with the same depth (3 hidden ELU layers) widened to the memory networks' parameter
# count (actor 168,391 vs LSTM actor 168,582; actor + critic 336,211 vs 336,903 with the 23-dim observation); arm name "mlpwide"
MLPWIDE_DIMS = (283, 283, 283)
CORE_HEADS = 4

# ── shared PPO safeguard (not a switch under test) ────────────────────────────
# Each action's exploration noise std is clamped to >= MIN_NOISE_STD after every optimizer step, for every
# L1 arm and every L2 network (added after the indoor pilots: stock PPO let an LSTM's std fall to
# ~0.001 on one action, the KL-adaptive learning rate collapsed to its floor and learning stopped).
# Earlier pilot runs not used in the article used None; all runs of the article use 0.1.
MIN_NOISE_STD = 0.1

# ── L1 switch values ──────────────────────────────────────────────────────────
DUAL_CLIP_C = 1.5
LAM_START, LAM_END = 0.90, 0.98


##
# Config classes (field names must exist here for Hydra overrides to work)
##


@configclass
class ModularPpoAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """RslRlPpoAlgorithmCfg + ModularPPO switches. All defaults = stock PPO."""

    class_name: str = "ModularPPO"
    dual_clip_param: float | None = None
    """None disables dual-clip. Must be > 1 + clip_param when set."""
    lam_schedule: str = "constant"
    """'constant' or 'linear'."""
    lam_start: float | None = None
    lam_end: float | None = None
    lam_schedule_iters: int | None = None
    """None = the planned number of training iterations."""
    min_noise_std: float | None = None
    """Lower bound on each action's exploration noise std (None = stock, unbounded)."""
    max_noise_std: float | None = None
    """Upper bound on each action's exploration noise std (None = stock, unbounded). Mechanism control only."""
    lr_schedule_file: str | None = None
    """Per-iteration learning rates (.npy) replayed instead of the KL-adaptive rule (needs schedule='fixed')."""


@configclass
class RNNCorePolicyCfg(RslRlPpoActorCriticRecurrentCfg):
    class_name: str = "RNNCoreActorCritic"
    core_hidden_dim: int = 128


@configclass
class GTrXLCorePolicyCfg(RslRlPpoActorCriticCfg):
    class_name: str = "GTrXLCoreActorCritic"
    core_dim: int = CORE_SIZES["gtrxl"]
    core_heads: int = CORE_HEADS
    core_memory_len: int = GTRXL_WINDOW


@configclass
class MambaCorePolicyCfg(RslRlPpoActorCriticCfg):
    class_name: str = "MambaCoreActorCritic"
    core_dim: int = CORE_SIZES["mamba"]
    core_d_state: int = 16
    core_d_conv: int = 4
    core_expand: int = 2


@configclass
class XLSTMCorePolicyCfg(RslRlPpoActorCriticCfg):
    class_name: str = "xLSTMCoreActorCritic"
    core_dim: int = CORE_SIZES["xlstm"]
    core_heads: int = CORE_HEADS


# legacy network configs (no shared front end, width-128 cores); kept so old runs stay documented
@configclass
class GTrXLPolicyCfg(RslRlPpoActorCriticCfg):
    class_name: str = "GTrXLActorCritic"
    gtrxl_hidden_dim: int = MEMORY_DIM
    gtrxl_num_layers: int = MEMORY_LAYERS
    gtrxl_num_heads: int = 4
    gtrxl_memory_len: int = GTRXL_WINDOW


@configclass
class XLSTMPolicyCfg(RslRlPpoActorCriticCfg):
    class_name: str = "xLSTMActorCritic"
    xlstm_hidden_dim: int = MEMORY_DIM
    xlstm_num_layers: int = MEMORY_LAYERS


@configclass
class MambaPolicyCfg(RslRlPpoActorCriticCfg):
    class_name: str = "MambaActorCritic"
    mamba_d_model: int = MEMORY_DIM  # output to the heads = MEMORY_DIM, like every other memory
    mamba_num_layers: int = MEMORY_LAYERS
    mamba_d_state: int = 16
    mamba_d_conv: int = 4
    mamba_expand: int = 1  # d_inner = d_model * expand = MEMORY_DIM


@configclass
class ModularRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name: str = "ModularOnPolicyRunner"
    # symmetric critic: the critic sees exactly the actor's observation (no privileged state),
    # because critic belief error is part of the mechanism under test
    obs_groups: dict[str, list[str]] = {"policy": ["policy"], "critic": ["policy"]}
    logger: str = "tensorboard"


##
# Builders
##


def _policy_cfg(l2: str):
    common = dict(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=list(HEAD_DIMS),
        critic_hidden_dims=list(HEAD_DIMS),
        activation="elu",
    )
    if l2 == "mlp":  # front end + heads, no core
        common.update(actor_hidden_dims=[FRONT_DIM, *HEAD_DIMS], critic_hidden_dims=[FRONT_DIM, *HEAD_DIMS])
        return RslRlPpoActorCriticCfg(**common)
    if l2 == "mlpwide": # control: parameter-matched MLP, same depth, no memory
        common.update(actor_hidden_dims=list(MLPWIDE_DIMS), critic_hidden_dims=list(MLPWIDE_DIMS))
        return RslRlPpoActorCriticCfg(**common)
    if l2 in ("lstm", "gru"):
        return RNNCorePolicyCfg(**common, rnn_type=l2, rnn_hidden_dim=FRONT_DIM, rnn_num_layers=1,
                                core_hidden_dim=CORE_SIZES[l2])
    if l2 == "gtrxl":
        return GTrXLCorePolicyCfg(**common)
    if l2 == "xlstm":
        return XLSTMCorePolicyCfg(**common)
    if l2 == "mamba":
        return MambaCorePolicyCfg(**common)
    raise ValueError(f"Unknown L2 arm '{l2}'. Expected one of {L2_ARMS}")


def _algorithm_cfg(l1: str, **overrides) -> ModularPpoAlgorithmCfg:
    cfg = ModularPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=8,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        min_noise_std=MIN_NOISE_STD,
    )
    if l1 in CONTROL_ARMS:
        l1, control = CONTROL_ARMS[l1]
        overrides = {**control, **overrides}
    if l1 not in L1_ARMS:
        raise ValueError(f"Unknown L1 arm '{l1}'. Expected one of {L1_ARMS} or {tuple(CONTROL_ARMS)}")
    if "dualclip" in l1:
        cfg.dual_clip_param = DUAL_CLIP_C
    if "lamsched" in l1:
        cfg.lam_schedule = "linear"
        cfg.lam_start, cfg.lam_end = LAM_START, LAM_END
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def make_runner_cfg(
    task_tag: str,
    l2: str,
    l1: str,
    num_steps_per_env: int = 48,
    max_iterations: int = 1000,
    save_interval: int = 50,
    alg_overrides: dict | None = None,
    lr_replay_dir: str | None = None,
) -> ModularRunnerCfg:
    """Build the agent config for one grid cell."""
    alg_overrides = dict(alg_overrides or {})
    if l1 in LR_REPLAY_ARMS:
        if not lr_replay_dir:
            raise ValueError(f"'{l1}' needs lr_replay_dir (set it in the task's define_grid call)")
        alg_overrides["lr_schedule_file"] = os.path.join(lr_replay_dir, f"{l2}_ppo_median_lr.npy")
    return ModularRunnerCfg(
        num_steps_per_env=num_steps_per_env,
        max_iterations=max_iterations,
        save_interval=save_interval,
        experiment_name=f"{task_tag}_{l2}_{l1}",
        run_name=f"{l2}_{l1}",
        policy=_policy_cfg(l2),
        algorithm=_algorithm_cfg(l1, **(alg_overrides or {})),
    )


def define_grid(module_globals: dict, task_tag: str, **defaults) -> dict[str, str]:
    """Create one factory per cell in `module_globals` and return gym entry-point kwargs.

    Returns ``{"rsl_rl_<l2>_<l1>_cfg_entry_point": "<module>:<l2>_<l1>", ...}``.
    """
    module_name = module_globals["__name__"]
    entry_points = {}
    for l2 in L2_ARMS:
        for l1 in (*L1_ARMS, *CONTROL_ARMS):
            name = f"{l2}_{l1}"
            module_globals[name] = partial(make_runner_cfg, task_tag, l2, l1, **defaults)
            entry_points[f"rsl_rl_{name}_cfg_entry_point"] = f"{module_name}:{name}"
    return entry_points
