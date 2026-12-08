# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Backwards-compatible name for the dual-clip arm.

The original AdaptiveDualClipPPO lived here and was always combined with a lambda schedule by
AdaptiveOnPolicyRunner, which confounded two L1 changes. Both are now independent switches on
:class:`ModularPPO`; this alias only keeps old imports working.
"""

from .modular_ppo import ModularPPO


class AdaptiveDualClipPPO(ModularPPO):
    """ModularPPO with dual-clip on by default (c = 1.5). The lambda schedule is NOT implied."""

    def __init__(self, policy, dual_clip_param: float = 1.5, **kwargs):
        super().__init__(policy, dual_clip_param=dual_clip_param, **kwargs)
