"""Evaluate the classical SAR baselines (sar_baselines.py) exactly like evaluate_sar.py evaluates policies.

Same task, same test conditions, same `--seed` (so the same 512 episode layouts as the RL policies), each env's
FIRST episode recorded, same CSV columns. One CSV row per baseline configuration.
Optionally also writes per-episode arrays (incl. the step at which each victim was confirmed) to an .npz per
baseline, used for the time-based search metrics.

    python scripts/uav_research/evaluate_baselines.py --condition nominal \
        --baselines lawnmower belief "lawnmower:altitude=1.5,lane_spacing=2.0" \
        --out logs/eval/baselines/nominal/baselines.csv --per_episode logs/eval/baselines/episodes --headless
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--task", default="Isaac-UAV-SAR-Direct-v0")
p.add_argument("--condition", default="nominal")
p.add_argument("--set", nargs="*", default=[], help="base env overrides key=value (e.g. position_fix_interval=20)")
p.add_argument("--baselines", nargs="+", required=True, help="[label@]kind[:key=val,key=val]")
p.add_argument("--num_envs", type=int, default=512)
p.add_argument("--seed", type=int, default=20261004, help="20261004 = the policies' evaluation layouts")
p.add_argument("--out", required=True)
p.add_argument("--per_episode", default=None, help="folder for per-episode .npz files")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402

from evaluate_conditions import CONDITIONS, FIELDS, SCALES, parse_value  # noqa: E402
from sar_baselines import BaselineCfg, SarBaseline  # noqa: E402

env_cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
base = {k: parse_value(v) for k, v in (s.split("=", 1) for s in args.set)}
overrides = {**base, **{**CONDITIONS, **SCALES}[args.condition]}
for k, v in overrides.items():
    if not hasattr(env_cfg, k):
        raise SystemExit(f"unknown env setting: {k}")
    setattr(env_cfg, k, v)
env_cfg.debug_vis = False
env_cfg.scene.env_spacing = max(env_cfg.scene.env_spacing, 1.5 * env_cfg.area_size)  # arenas must not overlap
env = gym.make(args.task, cfg=env_cfg)
u = env.unwrapped
n, dev = u.num_envs, u.device
K = u.cfg.num_victims

# record each env's first episode, just before the env clears its episode state
record = {}
orig_reset, orig_update = u._reset_idx, u._update_task_state


def hooked_update():
    orig_update()
    if "found_step" in record:  # step at which each victim was confirmed (first episode only)
        newly = u._found & (record["found_step"] < 0) & ~record["done"].unsqueeze(-1)
        record["found_step"] = torch.where(newly, u._ep_steps.unsqueeze(-1), record["found_step"])


def hooked_reset(env_ids):
    if "done" not in record:
        return orig_reset(env_ids)
    ids = u._robot._ALL_INDICES if env_ids is None else env_ids
    new = ids[(u._ep_steps[ids] > 0) & ~record["done"][ids]]
    if len(new):
        first = u._first_detection_step[new]
        record["done"][new] = True
        for key, val in {
            "success_rate": u._all_found[new].float(),
            "victims_found_frac": u._found[new].float().mean(-1),
            "victims_detected_frac": (u._det_count[new] > 0).float().mean(-1),
            "coverage_frac": u._covered[new].float().mean(-1),
            "collision_rate": u._collided[new].float(),
            "out_of_bounds_rate": u._out_of_bounds[new].float(),
            "battery_depleted_rate": u._battery_empty[new].float(),
            "episode_length_s": u._ep_steps[new].float() * u.step_dt,
            "false_positives_per_episode": u._false_positives[new].float(),
            "time_to_first_detection_s": torch.where(first >= 0, first.float() * u.step_dt, torch.nan),
        }.items():
            record[key][new] = val
    out = orig_reset(env_ids)
    ctrl = record.get("ctrl")
    if ctrl is not None:
        ctrl.reset(ids)
    return out


u._update_task_state = hooked_update


def priv_ok():
    """Outdoor task: the privileged baseline knows the active obstacles that reach its height (with 2 m margin)."""
    if not hasattr(u, "_obs_on"):
        return None
    return u._obs_on & (u._obs_h > u._local_pos()[:, 2:3] - 2.0)

u._reset_idx = hooked_reset

done_names = set()
if os.path.exists(args.out):
    done_names = {row["run_dir"] for row in csv.DictReader(open(args.out))}
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
new_file = not os.path.exists(args.out)
out = open(args.out, "a", newline="")
writer = csv.DictWriter(out, fieldnames=FIELDS)
if new_file:
    writer.writeheader()

for spec in args.baselines:
    label, _, spec = spec.rpartition("@")
    name = f"baseline:{label}:{spec}" if label else f"baseline:{spec}"
    if name in done_names:
        print(f"[base] skip (done): {spec}", flush=True)
        continue
    kind, _, kv = spec.partition(":")
    params = {k: parse_value(v) for k, v in (s.split("=", 1) for s in kv.split(",") if s)}
    bcfg = BaselineCfg(kind=kind, **params)

    record.clear()
    record["done"] = torch.ones(n, dtype=torch.bool, device=dev)
    for key in FIELDS[8:]:
        record[key] = torch.full((n,), torch.nan, device=dev)
    torch.manual_seed(args.seed)  # identical layouts for every baseline and every policy
    obs, _ = env.reset()
    ctrl = SarBaseline(bcfg, u.cfg, n, dev, u.step_dt)
    record["ctrl"] = ctrl
    record["found_step"] = torch.full((n, K), -1, dtype=torch.long, device=dev)
    record["done"][:] = False
    obs = obs["policy"]
    with torch.no_grad():
        for _ in range(int(u.max_episode_length) + 10):
            true_pos = u._local_pos() if bcfg.kind == "lawnmower_priv" else None
            act = ctrl.act(obs, true_pos=true_pos, true_obstacles=u._obstacles_xy, true_obstacles_ok=priv_ok())
            obs, _, _, _, _ = env.step(act)
            obs = obs["policy"]
            if bool(record["done"].all()):
                break
    if not bool(record["done"].all()):
        raise RuntimeError(f"{int((~record['done']).sum())} envs did not finish an episode")

    row = dict(run_dir=name, cell=f"baseline_{label or kind}", l2="baseline", l1=kind, seed=0, condition=args.condition,
               env_overrides=" ".join(f"{k}={v}" for k, v in {**overrides, **params}.items()), episodes=n)
    for key in FIELDS[8:]:
        v = record[key]
        row[key] = f"{torch.nanmean(v).item():.6f}" if bool(torch.isfinite(v).any()) else "nan"
    writer.writerow(row)
    out.flush()
    if args.per_episode:
        os.makedirs(args.per_episode, exist_ok=True)
        safe = label or spec.replace(":", "__").replace(",", "_").replace("=", "-")
        np.savez(os.path.join(args.per_episode, f"{args.condition}__{safe}.npz"),
                 found_step=record["found_step"].cpu().numpy(), step_dt=u.step_dt,
                 **{k: record[k].cpu().numpy() for k in FIELDS[8:]})
    print(f"[base] {args.condition:15s} {spec:60s} success={row['success_rate']} found={row['victims_found_frac']} "
          f"coll={row['collision_rate']} oob={row['out_of_bounds_rate']} batt={row['battery_depleted_rate']}",
          flush=True)

out.close()
sys.stdout.flush()
os._exit(0)  # Isaac Sim's own shutdown can hang; results are already written
