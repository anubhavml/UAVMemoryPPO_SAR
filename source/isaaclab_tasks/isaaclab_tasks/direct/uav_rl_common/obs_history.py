# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Observation history buffer for direct-workflow envs (delay and frame stacking)."""

from __future__ import annotations

import torch


class ObsHistory:
    """Ring buffer of the last ``length`` observations per env.

    After a reset the next pushed observation fills the whole buffer (repeat-first-frame), so a
    freshly reset env never sees the previous episode.
    """

    def __init__(self, num_envs: int, obs_dim: int, length: int, device: str | torch.device):
        if length < 1:
            raise ValueError(f"ObsHistory length must be >= 1, got {length}")
        self.length = length
        self.buf = torch.zeros(num_envs, length, obs_dim, device=device)
        self._needs_fill = torch.ones(num_envs, dtype=torch.bool, device=device)

    def reset(self, env_ids: torch.Tensor | None = None):
        if env_ids is None:
            self._needs_fill[:] = True
        else:
            self._needs_fill[env_ids] = True

    def push(self, obs: torch.Tensor):
        self.buf = torch.roll(self.buf, shifts=-1, dims=1)
        self.buf[:, -1] = obs
        if self._needs_fill.any():
            fill = self._needs_fill
            self.buf[fill] = obs[fill].unsqueeze(1).expand(-1, self.length, -1)
            self._needs_fill[:] = False

    @property
    def oldest(self) -> torch.Tensor:
        """Observation delayed by ``length - 1`` steps."""
        return self.buf[:, 0]

    @property
    def stacked(self) -> torch.Tensor:
        """All frames concatenated, oldest first: [num_envs, length * obs_dim]."""
        return self.buf.reshape(self.buf.shape[0], -1)
