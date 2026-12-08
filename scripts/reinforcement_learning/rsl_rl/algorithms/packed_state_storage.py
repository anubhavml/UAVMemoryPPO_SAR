# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Rollout storage for recurrent policies whose state is not an LSTM/GRU-shaped tensor.

rsl_rl's RolloutStorage saves the recurrent state at every step and assumes each state tensor is
[num_layers, num_envs, hidden]. GTrXL (sliding window), Mamba (SSM + conv state) and xLSTM
(h, c, n, m) do not fit that, and storing their full state at every step costs gigabytes.

The PPO update only needs the state at the START of each trajectory segment. Inside one rollout,
every segment that does not begin at t=0 begins right after a reset, where the policy state is
zero (``policy.reset(dones)`` runs before the next ``act``). So only the state at t=0 is needed.

State convention: a tuple of tensors, each with the environment dimension at index 1.
"""

from __future__ import annotations

import torch

from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import split_and_pad_trajectories


class PackedStateRolloutStorage(RolloutStorage):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.state_t0_a: tuple[torch.Tensor, ...] | None = None
        self.state_t0_c: tuple[torch.Tensor, ...] | None = None

    def _save_hidden_states(self, hidden_states):
        if self.step != 0:
            return
        if hidden_states is None:
            self.state_t0_a = self.state_t0_c = None
            return
        hid_a, hid_c = hidden_states
        # None means "not initialised yet", i.e. zeros
        self.state_t0_a = None if hid_a is None else tuple(h.clone() for h in hid_a)
        self.state_t0_c = None if hid_c is None else tuple(h.clone() for h in hid_c)

    @staticmethod
    def _gather(state, env_idx, starts_at_t0):
        if state is None:
            return None
        out = []
        for s in state:
            g = s[:, env_idx]
            mask = starts_at_t0.view(1, -1, *([1] * (g.dim() - 2))).to(g.dtype)
            out.append((g * mask).contiguous())
        return tuple(out)

    def recurrent_mini_batch_generator(self, num_mini_batches, num_epochs=8):
        if self.training_type != "rl":
            raise ValueError("This function is only available for reinforcement learning training.")
        padded_obs_trajectories, trajectory_masks = split_and_pad_trajectories(self.observations, self.dones)

        # trajectory bookkeeping (split_and_pad orders trajectories env-major)
        dones = self.dones.squeeze(-1)
        last_was_done = torch.zeros_like(dones, dtype=torch.bool)
        last_was_done[1:] = dones[:-1]
        last_was_done[0] = True
        env_major = last_was_done.permute(1, 0)  # [N, T]
        num_envs, num_steps = env_major.shape
        env_ids = torch.arange(num_envs, device=self.device).unsqueeze(1).expand(num_envs, num_steps)
        traj_env = env_ids[env_major]
        t0 = torch.zeros_like(env_major)
        t0[:, 0] = True
        traj_starts_at_t0 = t0[env_major]

        mini_batch_size = self.num_envs // num_mini_batches
        for ep in range(num_epochs):
            first_traj = 0
            for i in range(num_mini_batches):
                start = i * mini_batch_size
                stop = (i + 1) * mini_batch_size

                trajectories_batch_size = torch.sum(last_was_done[:, start:stop])
                last_traj = first_traj + trajectories_batch_size

                masks_batch = trajectory_masks[:, first_traj:last_traj]
                obs_batch = padded_obs_trajectories[:, first_traj:last_traj]
                actions_batch = self.actions[:, start:stop]
                old_mu_batch = self.mu[:, start:stop]
                old_sigma_batch = self.sigma[:, start:stop]
                returns_batch = self.returns[:, start:stop]
                advantages_batch = self.advantages[:, start:stop]
                values_batch = self.values[:, start:stop]
                old_actions_log_prob_batch = self.actions_log_prob[:, start:stop]

                sel_env = traj_env[first_traj:last_traj]
                sel_t0 = traj_starts_at_t0[first_traj:last_traj]
                hid_a_batch = self._gather(self.state_t0_a, sel_env, sel_t0)
                hid_c_batch = self._gather(self.state_t0_c, sel_env, sel_t0)

                yield obs_batch, actions_batch, values_batch, advantages_batch, returns_batch, old_actions_log_prob_batch, old_mu_batch, old_sigma_batch, (
                    hid_a_batch,
                    hid_c_batch,
                ), masks_batch

                first_traj = last_traj
