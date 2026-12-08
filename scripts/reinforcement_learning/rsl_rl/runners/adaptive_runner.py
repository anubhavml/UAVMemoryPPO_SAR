# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Backwards-compatible import path. See runners/modular_runner.py.

The old AdaptiveOnPolicyRunner always injected dual-clip AND a lambda schedule, whatever the task
config said. ModularOnPolicyRunner only applies what the algorithm config switches on.
"""

from .modular_runner import AdaptiveOnPolicyRunner, ModularOnPolicyRunner  # noqa: F401
