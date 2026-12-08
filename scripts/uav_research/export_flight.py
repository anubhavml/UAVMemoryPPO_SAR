"""Export one flight of a trained policy for the Blender video.

Flies one agent on one layout (same layouts as record_episodes.py / record_video.py for the same --num_envs/--seed) and
saves, for every step of that layout's first episode, the vehicle pose (env-local position + orientation quaternion
w, x, y, z), the sensor footprint radius, counted detections, confirmed victims, position-fix events and sensor
dropout, plus the arena (victims, pillars, home, sizes). No rendering; the npz is read by blender_flight_video.py.

    python scripts/uav_research/export_flight.py --task Isaac-UAV-SAR-Arena12-Direct-v0 --condition t_mod06 \
        --set altitude_limit=4.9 altitude_limit_gain=2.0 --layout 5 --agent <run dir> --out <file.npz> --headless
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reinforcement_learning", "rsl_rl"))
sys.path.insert(0, os.path.dirname(__file__))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--task", default="Isaac-UAV-SAR-Arena12-Direct-v0")
p.add_argument("--condition", default="t_mod06")
p.add_argument("--set", nargs="*", default=[])
p.add_argument("--agent", required=True, help="run dir")
p.add_argument("--num_envs", type=int, default=16)
p.add_argument("--seed", type=int, default=4242)
p.add_argument("--layout", type=int, default=5)
p.add_argument("--checkpoint", default="model_1499.pt")
p.add_argument("--out", required=True, help="npz path; with --all_layouts a directory (one npz per layout)")
p.add_argument("--all_layouts", action="store_true", help="export every env's first episode")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402

from evaluate_conditions import CONDITIONS, parse_value  # noqa: E402
from runners.modular_runner import ModularOnPolicyRunner  # noqa: E402

env_cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
for k, v in {**{k: parse_value(v) for k, v in (x.split("=", 1) for x in args.set)},
             **CONDITIONS[args.condition]}.items():
    setattr(env_cfg, k, v)
env_cfg.debug_vis = False
genv = gym.make(args.task, cfg=env_cfg)
u = genv.unwrapped
env = RslRlVecEnvWrapper(genv)
dev, L = u.device, args.layout

exp = os.path.basename(os.path.dirname(os.path.normpath(args.agent)))
l2, l1 = re.sub(r"^(uav_sar|sar_arena\d+(?:randbat|privpos)?)_", "", exp).split("_", 1)
agent_dict = load_cfg_from_registry(args.task, f"rsl_rl_{l2}_{l1}_cfg_entry_point").to_dict()
saved = os.path.join(args.agent, "params", "agent.yaml")
if os.path.exists(saved):
    import yaml
    agent_dict["policy"] = dict(yaml.unsafe_load(open(saved)).get("policy") or agent_dict["policy"])
runner = ModularOnPolicyRunner(env, agent_dict, log_dir=None, device=dev)
runner.load(os.path.join(args.agent, args.checkpoint))
pol, pol_nn = runner.get_inference_policy(device=dev), runner.alg.policy

torch.manual_seed(args.seed)  # identical layouts to record_episodes.py
env.reset()
obs = env.get_observations()
pol_nn.reset(torch.ones(u.num_envs, dtype=torch.bool, device=dev))
tan = math.tan(math.radians(env_cfg.sensor_half_fov_deg))
LAYOUTS = list(range(u.num_envs)) if args.all_layouts else [L]
ORIG = {e: u._terrain.env_origins[e].cpu().numpy() for e in LAYOUTS}
ARENA = {e: dict(victims=u._victims_xy[e].cpu().numpy(), pillars=u._obstacles_xy[e].cpu().numpy(),
                 home=(u._home_w[e].cpu().numpy() - ORIG[e])) for e in LAYOUTS}
KEYS = ("pos", "quat", "action", "r_fp", "counted", "det_count", "found", "fix", "dropout")
REC = {e: {k: [] for k in KEYS} for e in LAYOUTS}
END = {}
with torch.no_grad():
    for t in range(int(env_cfg.episode_length_s / u.step_dt) + 2):
        d = u._robot.data
        live = [e for e in LAYOUTS if e not in END]
        if not live:
            break
        pos_all, quat_all = d.root_pos_w.cpu().numpy(), d.root_quat_w.cpu().numpy()
        det, fnd, drp = u._det_count.cpu().numpy(), u._found.cpu().numpy(), u._dropout.cpu().numpy()
        for e in live:
            pw = pos_all[e] - ORIG[e]
            r = REC[e]
            r["pos"].append(pw); r["quat"].append(quat_all[e]); r["r_fp"].append(max(pw[2], 0.05) * tan)
            r["det_count"].append(det[e].copy()); r["found"].append(fnd[e].copy()); r["dropout"].append(bool(drp[e]))
        act = pol(obs)
        nf_before = u._next_fix.cpu().numpy().copy()
        obs, _, dones, _ = env.step(act)
        pol_nn.reset(dones)
        # the fix schedule moves forward exactly on the steps where a position fix is delivered
        nf_after, cnt, dn = u._next_fix.cpu().numpy(), u._new_counted.cpu().numpy(), dones.cpu().numpy()
        af, col, oob = u._all_found.cpu().numpy(), u._collided.cpu().numpy(), u._out_of_bounds.cpu().numpy()
        a_np = act.cpu().numpy()
        for e in live:
            r = REC[e]
            r["action"].append(a_np[e]); r["fix"].append(bool(nf_after[e] != nf_before[e]))
            r["counted"].append(float(cnt[e]))
            if bool(dn[e]):
                END[e] = ("all found" if bool(af[e]) else "collision" if bool(col[e])
                          else "out of bounds" if bool(oob[e]) else "time limit / battery")
for e in LAYOUTS:
    end = END.get(e, "time limit")
    out = {k: np.asarray(v) for k, v in REC[e].items()}
    if end == "all found":  # the env clears its state on reset, so the last confirmation is added here
        out["found"][-1] = True
    path = os.path.join(args.out, f"flight_L{e:02d}.npz") if args.all_layouts else args.out
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez(path, **out, **ARENA[e], step_dt=u.step_dt, area=float(env_cfg.area_size),
             ceiling=float(env_cfg.ceiling_altitude), obstacle_radius=float(env_cfg.obstacle_radius),
             fov_deg=float(env_cfg.sensor_half_fov_deg), end=end, condition=args.condition, agent=args.agent,
             layout=e, seed=args.seed)
    print(f"[flight] layout {e:2d}: {len(out['pos'])} steps ({len(out['pos']) * u.step_dt:.1f} s), end: {end}, "
          f"found {int(out['found'][-1].sum())}/{len(ARENA[e]['victims'])}, fixes {int(out['fix'].sum())} -> {path}",
          flush=True)
env.close()
app.close()
