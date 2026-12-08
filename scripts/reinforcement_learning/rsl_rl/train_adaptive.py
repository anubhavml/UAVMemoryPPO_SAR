# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Deprecated entry point, kept so old commands still work.

The runner and every L1 switch (dual-clip, lambda schedule) now come from the task's agent config,
so train.py handles all arms. This file just forwards to it with the same arguments.

    ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task <TASK> [--agent <ENTRY_POINT>]
"""

import os
import runpy
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.argv[0] = os.path.join(_here, "train.py")
runpy.run_path(sys.argv[0], run_name="__main__")
