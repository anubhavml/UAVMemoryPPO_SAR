# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""ModularOnPolicyRunner: OnPolicyRunner that runs every L1 x L2 cell from one code path.

Differences from rsl_rl's OnPolicyRunner:
  * policy and algorithm classes are resolved from explicit registries (no eval, no silent
    ImportError swallowing), so GTrXL / Mamba / xLSTM and ModularPPO are always available;
  * the lambda schedule length defaults to the planned number of iterations and survives resume;
  * mechanism diagnostics from ModularPPO are logged under "Mechanism/*";
  * parameter counts are logged once under "Model/*" (needed for the parameter-matched ablation).

The L1 switches live in the algorithm config (dual_clip_param, lam_schedule, ...), NOT at the
runner level: the runner never turns a modification on by itself.
"""

from __future__ import annotations

import os
import sys
import warnings

_this_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_this_dir)  # scripts/reinforcement_learning/rsl_rl/
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

from algorithms.modular_ppo import ModularPPO  # noqa: E402
from policies.hybrid_actor_critic import (  # noqa: E402
    GTrXLActorCritic,
    GTrXLCoreActorCritic,
    MambaActorCritic,
    MambaCoreActorCritic,
    PopGymGRUActorCritic,
    RNNCoreActorCritic,
    xLSTMActorCritic,
    xLSTMCoreActorCritic,
)  # noqa: E402

from rsl_rl.algorithms import PPO  # noqa: E402
from rsl_rl.modules import ActorCritic, ActorCriticRecurrent, resolve_rnd_config, resolve_symmetry_config  # noqa: E402
from rsl_rl.runners.on_policy_runner import OnPolicyRunner  # noqa: E402

POLICY_CLASSES = {
    "ActorCritic": ActorCritic,
    "ActorCriticRecurrent": ActorCriticRecurrent,
    "GTrXLActorCritic": GTrXLActorCritic,
    "MambaActorCritic": MambaActorCritic,
    "xLSTMActorCritic": xLSTMActorCritic,
    "PopGymGRUActorCritic": PopGymGRUActorCritic,
    "RNNCoreActorCritic": RNNCoreActorCritic,
    "GTrXLCoreActorCritic": GTrXLCoreActorCritic,
    "MambaCoreActorCritic": MambaCoreActorCritic,
    "xLSTMCoreActorCritic": xLSTMCoreActorCritic,
}

ALGORITHM_CLASSES = {
    # stock rsl_rl PPO, kept for numerical-equivalence checks against ModularPPO with all switches off
    "PPO": PPO,
    "ModularPPO": ModularPPO,
}


class ModularOnPolicyRunner(OnPolicyRunner):
    def _construct_algorithm(self, obs):
        self.alg_cfg = resolve_rnd_config(self.alg_cfg, obs, self.cfg["obs_groups"], self.env)
        self.alg_cfg = resolve_symmetry_config(self.alg_cfg, self.env)

        if self.cfg.get("empirical_normalization") is not None:
            warnings.warn(
                "The `empirical_normalization` parameter is deprecated. Please set `actor_obs_normalization` and "
                "`critic_obs_normalization` as part of the `policy` configuration instead.",
                DeprecationWarning,
            )
            if self.policy_cfg.get("actor_obs_normalization") is None:
                self.policy_cfg["actor_obs_normalization"] = self.cfg["empirical_normalization"]
            if self.policy_cfg.get("critic_obs_normalization") is None:
                self.policy_cfg["critic_obs_normalization"] = self.cfg["empirical_normalization"]

        policy_name = self.policy_cfg.pop("class_name")
        alg_name = self.alg_cfg.pop("class_name")
        if policy_name not in POLICY_CLASSES:
            raise ValueError(f"Unknown policy class '{policy_name}'. Known: {list(POLICY_CLASSES)}")
        if alg_name not in ALGORITHM_CLASSES:
            raise ValueError(f"Unknown algorithm class '{alg_name}'. Known: {list(ALGORITHM_CLASSES)}")

        actor_critic = POLICY_CLASSES[policy_name](
            obs, self.cfg["obs_groups"], self.env.num_actions, **self.policy_cfg
        ).to(self.device)

        alg_cls = ALGORITHM_CLASSES[alg_name]
        if alg_cls is PPO:
            # stock PPO does not know the modular keys; they must be at their "off" values
            for key, off in (("dual_clip_param", None), ("lam_schedule", "constant")):
                if self.alg_cfg.get(key, off) != off:
                    raise ValueError(f"Algorithm 'PPO' (stock) cannot use {key}={self.alg_cfg[key]}; use 'ModularPPO'.")
            for key in ("dual_clip_param", "lam_schedule", "lam_start", "lam_end", "lam_schedule_iters"):
                self.alg_cfg.pop(key, None)

        alg = alg_cls(actor_critic, device=self.device, **self.alg_cfg, multi_gpu_cfg=self.multi_gpu_cfg)
        alg.init_storage("rl", self.env.num_envs, self.num_steps_per_env, obs, [self.env.num_actions])

        self.param_counts = {
            "actor_critic": sum(p.numel() for p in actor_critic.parameters()),
            "actor": sum(p.numel() for n, p in actor_critic.named_parameters() if "_c." not in n and not n.startswith("critic")),
        }
        print(f"[ModularOnPolicyRunner] policy={policy_name} algorithm={alg_name} params={self.param_counts}")
        return alg

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
        if isinstance(self.alg, ModularPPO):
            self.alg.iteration = self.current_learning_iteration
            if not self.alg.lam_schedule_iters:
                self.alg.lam_schedule_iters = self.current_learning_iteration + num_learning_iterations
        super().learn(num_learning_iterations, init_at_random_ep_len)

    def save(self, path: str, infos=None):
        """Also stores the adaptive learning rate, so a resumed run continues with it (resume, run_grid.py)."""
        infos = dict(infos or {})
        infos["learning_rate"] = float(self.alg.learning_rate)
        super().save(path, infos)

    def load(self, path: str, load_optimizer: bool = True, map_location: str | None = None):
        infos = super().load(path, load_optimizer, map_location)
        lr = (infos or {}).get("learning_rate")
        if lr is not None and load_optimizer:
            self.alg.learning_rate = lr
            for group in self.alg.optimizer.param_groups:
                group["lr"] = lr
        return infos

    def log(self, locs: dict, width: int = 80, pad: int = 35):
        super().log(locs, width, pad)
        if self.writer is None:
            return
        it = locs["it"]
        for key, value in getattr(self.alg, "diagnostics", {}).items():
            self.writer.add_scalar(f"Mechanism/{key}", value, it)
        if it == locs["start_iter"]:
            for key, value in self.param_counts.items():
                self.writer.add_scalar(f"Model/num_params_{key}", value, it)


# Backwards-compatible name used by the old train_adaptive.py
AdaptiveOnPolicyRunner = ModularOnPolicyRunner
