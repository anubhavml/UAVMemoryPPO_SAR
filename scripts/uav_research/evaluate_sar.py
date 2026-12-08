"""Deterministic evaluation of trained SAR policies, nominal and under harsher test conditions.

One process = one SAR task variant (main or FS8) x one test condition x a list of trained runs.
For every policy the environment is re-seeded, so all policies face the same `--num_envs` episode layouts
(victims, obstacles, start, initial wind). Each env's FIRST episode is recorded (episodes are not cut short and
early-ending layouts are not over-represented). Actions are the policy mean (no exploration noise).
The training environment is never changed: conditions are applied to this evaluation process only.

Results are appended per policy to a CSV, so an interrupted evaluation resumes where it stopped.

    python scripts/uav_research/evaluate_sar.py --task Isaac-UAV-SAR-Direct-v0 --condition nominal \
        --runs logs/rsl_rl/uav_sar_lstm_ppo/<run folder> ... --out logs/eval/eval_results/nominal/x.csv --headless
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reinforcement_learning", "rsl_rl"))

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.dirname(__file__))
from evaluate_conditions import CONDITIONS, FIELDS, INDOOR_FIELDS, parse_value  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--task", required=True)
p.add_argument("--condition", required=True, choices=sorted(CONDITIONS))
p.add_argument("--set", nargs="*", default=[], help="base env overrides key=value (e.g. position_fix_interval=20)")
p.add_argument("--runs", nargs="+", required=True, help="trained run directories")
p.add_argument("--checkpoint", default="model_1499.pt")
p.add_argument("--num_envs", type=int, default=512)
p.add_argument("--seed", type=int, default=20261004)
p.add_argument("--out", required=True)
p.add_argument("--per_episode", default=None,
               help="folder for per-episode .npz files (incl. the step each victim was confirmed; time-based metrics)")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402

from runners.modular_runner import ModularOnPolicyRunner  # noqa: E402

RUN_RE = re.compile(r"^(?:\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_)?(?P<cell>.+)_s(?P<seed>\d+)$")  # date prefix optional (published run folders have none)


env_cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
base = {k: parse_value(v) for k, v in (s.split("=", 1) for s in args.set)}
overrides = {**base, **CONDITIONS[args.condition]}
for k, v in overrides.items():
    if not hasattr(env_cfg, k):
        raise SystemExit(f"unknown env setting: {k}")
    setattr(env_cfg, k, v)
env_cfg.debug_vis = False
env = gym.make(args.task, cfg=env_cfg)
u = env.unwrapped
INDOOR = hasattr(u, "_victim_room")
if INDOOR:
    FIELDS = FIELDS + INDOOR_FIELDS

# record each env's first episode, just before the env clears its episode state
record = {}
orig_reset, orig_update = u._reset_idx, u._update_task_state


def hooked_update():
    orig_update()
    if "found_step" in record:  # step at which each victim was confirmed (first episode only)
        newly = u._found & (record["found_step"] < 0) & ~record["done"].unsqueeze(-1)
        record["found_step"] = torch.where(newly, u._ep_steps.unsqueeze(-1), record["found_step"])


def hooked_reset(env_ids):
    if "done" not in record:  # resets before the first policy is loaded (env creation, wrapper init)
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
        if INDOOR:  # shares per episode (nan when the episode has no victim of that kind)
            f, r, ut = u._found[new], u._victim_room[new], u._under_table[new]
            frac = lambda m: torch.where(m.any(-1), (f & m).sum(-1).float() / m.sum(-1).clamp(min=1), torch.nan)  # noqa: E731
            record["found_frac_home_room"][new] = frac(r == 0)
            record["found_frac_other_rooms"][new] = frac(r > 0)
            record["found_frac_under_table"][new] = frac(ut)
            record["reached_other_room"][new] = u._rooms_visited[new, 1:].any(-1).float()
            record["rooms_visited"][new] = u._rooms_visited[new].float().sum(-1)
    return orig_reset(env_ids)


u._reset_idx = hooked_reset
u._update_task_state = hooked_update
env = RslRlVecEnvWrapper(env)

done_runs = set()
if os.path.exists(args.out):
    done_runs = {row["run_dir"] for row in csv.DictReader(open(args.out))}
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
new_file = not os.path.exists(args.out)
out = open(args.out, "a", newline="")
writer = csv.DictWriter(out, fieldnames=FIELDS)
if new_file:
    writer.writeheader()

for run_dir in args.runs:
    run_dir = os.path.normpath(run_dir)
    if run_dir in done_runs:
        print(f"[eval] skip (done): {run_dir}", flush=True)
        continue
    m = RUN_RE.match(os.path.basename(run_dir))
    exp = os.path.basename(os.path.dirname(run_dir))  # uav_sar_<l2>_<l1> or sar_(outdoor|indoor)<size>_<l2>_<l1>
    l2, l1 = re.sub(r"^(?:_schedtest_)?(uav_sar|sar_outdoor\d+|sar_indoor\d+|sar_arena\d+(?:randbat|privpos|estpos|fs\d+)?)_", "", exp).split("_", 1)
    agent_cfg = load_cfg_from_registry(args.task.replace("-FS8", ""), f"rsl_rl_{l2}_{l1}_cfg_entry_point")
    agent_dict = agent_cfg.to_dict()
    saved = os.path.join(run_dir, "params", "agent.yaml")  # rebuild exactly the network the run was trained with
    if os.path.exists(saved):
        saved_policy = yaml.unsafe_load(open(saved)).get("policy")
        if saved_policy:
            diff = {k: v for k, v in saved_policy.items() if agent_dict["policy"].get(k) != v}
            if diff:
                print(f"[eval] {os.path.basename(run_dir)}: network from params/agent.yaml, differs in {diff}", flush=True)
            agent_dict["policy"] = dict(saved_policy)
    runner = ModularOnPolicyRunner(env, agent_dict, log_dir=None, device=u.device)
    runner.load(os.path.join(run_dir, args.checkpoint))
    policy = runner.get_inference_policy(device=u.device)
    policy_nn = runner.alg.policy

    n = u.num_envs
    record.clear()
    # done=True while resetting, so the previous policy's unfinished episodes are not recorded
    record["done"] = torch.ones(n, dtype=torch.bool, device=u.device)
    for key in FIELDS[8:]:
        record[key] = torch.full((n,), torch.nan, device=u.device)
    torch.manual_seed(args.seed)  # identical layouts for every policy
    env.reset()
    record["found_step"] = torch.full((n, u.cfg.num_victims), -1, dtype=torch.long, device=u.device)
    record["done"][:] = False
    obs = env.get_observations()
    policy_nn.reset(torch.ones(n, dtype=torch.bool, device=u.device))
    with torch.no_grad():  # not inference_mode: env buffers touched here are modified in place on reset
        for _ in range(int(u.max_episode_length) + 10):
            obs, _, dones, _ = env.step(policy(obs))
            policy_nn.reset(dones)
            if bool(record["done"].all()):
                break
    if not bool(record["done"].all()):
        raise RuntimeError(f"{int((~record['done']).sum())} envs did not finish an episode")

    row = dict(run_dir=run_dir, cell=m["cell"], l2=l2, l1=l1, seed=m["seed"], condition=args.condition,
               env_overrides=" ".join(f"{k}={v}" for k, v in overrides.items()), episodes=n)
    for key in FIELDS[8:]:
        v = record[key]
        row[key] = f"{torch.nanmean(v).item():.6f}" if bool(torch.isfinite(v).any()) else "nan"
    writer.writerow(row)
    out.flush()
    if args.per_episode:
        os.makedirs(args.per_episode, exist_ok=True)
        np.savez(os.path.join(args.per_episode, f"{args.condition}__{os.path.basename(run_dir)}.npz"),
                 found_step=record["found_step"].cpu().numpy(), step_dt=u.step_dt,
                 **{k: record[k].cpu().numpy() for k in FIELDS[8:]})
    print(f"[eval] {args.condition:15s} {m['cell']:40s} s{m['seed']}  success={row['success_rate']}", flush=True)

out.close()
sys.stdout.flush()
os._exit(0)  # Isaac Sim's own shutdown can hang; results are already written
