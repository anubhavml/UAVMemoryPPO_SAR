"""Linear probe: can the true horizontal position be decoded from a policy's internal features between position fixes?

Control set 3. Each policy flies its first episode on `--num_envs` layouts (same layouts for every policy,
mean action, as in evaluate_sar.py). At every `--every`-th step we record, per env, two 128-value feature vectors of
the actor:
  head_in   the input of the action head (the memory output for the memory networks, the raw observation for the MLP)
  head_h1   the output of the first hidden layer of the action head (128 values for every network)
together with the true horizontal position at the time of the newest observation and the number of steps since the
last position fix in that observation. A ridge regression (standardised features, closed form) is fitted on the
samples of half of the envs and evaluated on the other half. Reported per policy (RMSE in metres, test envs):
  rmse_mean     predicting the mean position (no information)
  rmse_lastfix  holding the last position fix (what a policy that only stores the fix would know)
  rmse_<feat>   decoded from the features, over all samples and over samples >= 1 s after the last fix (_gap)
  *_disp_*      the same for the displacement since the last fix (true position - last fix), the part a policy
                must integrate between fixes; rmse_disp_zero_gap predicts no displacement (= rmse_lastfix_gap)
Results are appended per policy to a CSV (resumable). Simulation only; one process = one task x one condition.

    python scripts/uav_research/probe_memory.py --task Isaac-UAV-SAR-Arena12-Direct-v0 --condition nominal \
        --runs logs/rsl_rl/sar_arena12_gru_ppo/*_s[1-5] ... --out logs/eval/test_controls_3/probe/probe.csv --headless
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
from evaluate_conditions import CONDITIONS, parse_value  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--task", required=True)
p.add_argument("--condition", default="nominal", choices=sorted(CONDITIONS))
p.add_argument("--set", nargs="*", default=[], help="base env overrides key=value")
p.add_argument("--runs", nargs="+", required=True)
p.add_argument("--checkpoint", default="model_1499.pt")
p.add_argument("--num_envs", type=int, default=256)
p.add_argument("--steps", type=int, default=800, help="steps per env (first episode only)")
p.add_argument("--every", type=int, default=4, help="record every k-th step")
p.add_argument("--ridge", type=float, default=1.0)
p.add_argument("--gap_steps", type=int, default=20, help="'_gap' metrics use samples >= this many steps after a fix")
p.add_argument("--seed", type=int, default=6)
p.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402

from runners.modular_runner import ModularOnPolicyRunner  # noqa: E402

RUN_RE = re.compile(r"^(?:\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_)?(?P<cell>.+)_s(?P<seed>\d+)$")  # date prefix optional (published run folders have none)
FIELDS = ["run_dir", "cell", "l2", "l1", "seed", "condition", "n_train", "n_test", "n_test_gap", "rmse_mean",
          "rmse_lastfix", "rmse_lastfix_gap", "rmse_head_in", "rmse_head_in_gap", "rmse_head_h1", "rmse_head_h1_gap",
          "r2_head_in_gap", "r2_head_h1_gap", "rmse_disp_zero_gap", "rmse_disp_in_gap", "rmse_disp_h1_gap",
          "r2_disp_in_gap", "r2_disp_h1_gap"]

env_cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
overrides = {**{k: parse_value(v) for k, v in (s.split("=", 1) for s in args.set)}, **CONDITIONS[args.condition]}
for k, v in overrides.items():
    if not hasattr(env_cfg, k):
        raise SystemExit(f"unknown env setting: {k}")
    setattr(env_cfg, k, v)
env_cfg.debug_vis = False
env = gym.make(args.task, cfg=env_cfg)
u = env.unwrapped
env = RslRlVecEnvWrapper(env)
D = u._base_obs_dim
FLAG = D * (env_cfg.frame_stack - 1) + 5  # fix flag of the newest frame (vel 3, fix xy 2, flag 1)
FIX = slice(D * (env_cfg.frame_stack - 1) + 3, D * (env_cfg.frame_stack - 1) + 5)
HALF = env_cfg.area_size / 2

done_runs = set()
if os.path.exists(args.out):
    done_runs = {row["run_dir"] for row in csv.DictReader(open(args.out))}
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
new_file = not os.path.exists(args.out)
out = open(args.out, "a", newline="")
writer = csv.DictWriter(out, fieldnames=FIELDS)
if new_file:
    writer.writeheader()


def ridge_rmse(xtr, ytr, xte, yte, lam):
    mu, sd = xtr.mean(0), xtr.std(0).clamp(min=1e-6)
    a, b = (xtr - mu) / sd, (xte - mu) / sd
    a = torch.cat([a, torch.ones(len(a), 1, device=a.device)], 1)
    b = torch.cat([b, torch.ones(len(b), 1, device=b.device)], 1)
    reg = lam * torch.eye(a.shape[1], device=a.device)
    reg[-1, -1] = 0.0
    w = torch.linalg.solve(a.T @ a + reg, a.T @ ytr)
    err = b @ w - yte
    return err, w


def rmse(err):
    return torch.sqrt((err ** 2).sum(-1).mean()).item() if len(err) else float("nan")


for run_dir in args.runs:
    run_dir = os.path.normpath(run_dir)
    if run_dir in done_runs:
        print(f"[probe] skip (done): {run_dir}", flush=True)
        continue
    m = RUN_RE.match(os.path.basename(run_dir))
    exp = os.path.basename(os.path.dirname(run_dir))
    l2, l1 = re.sub(r"^(?:_schedtest_)?(uav_sar|sar_outdoor\d+|sar_indoor\d+|sar_arena\d+(?:randbat|privpos|estpos|fs\d+)?)_",
                    "", exp).split("_", 1)
    agent_dict = load_cfg_from_registry(args.task, f"rsl_rl_{l2}_{l1}_cfg_entry_point").to_dict()
    saved = os.path.join(run_dir, "params", "agent.yaml")
    if os.path.exists(saved):
        saved_policy = yaml.unsafe_load(open(saved)).get("policy")
        if saved_policy:
            agent_dict["policy"] = dict(saved_policy)
    runner = ModularOnPolicyRunner(env, agent_dict, log_dir=None, device=u.device)
    runner.load(os.path.join(run_dir, args.checkpoint))
    policy = runner.get_inference_policy(device=u.device)
    policy_nn = runner.alg.policy
    cap = {}
    h_in = policy_nn.actor[0].register_forward_pre_hook(lambda mod, inp: cap.__setitem__("in", inp[0].detach()))
    h_h1 = policy_nn.actor[1].register_forward_hook(lambda mod, inp, o: cap.__setitem__("h1", o.detach()))

    n = u.num_envs
    torch.manual_seed(args.seed)  # identical layouts for every policy
    env.reset()
    obs = env.get_observations()
    policy_nn.reset(torch.ones(n, dtype=torch.bool, device=u.device))
    alive = torch.ones(n, dtype=torch.bool, device=u.device)
    since = torch.zeros(n, device=u.device)
    lastfix = torch.zeros(n, 2, device=u.device)
    rec = {k: [] for k in ("in", "h1", "pos", "lastfix", "since", "env")}
    env_idx = torch.arange(n, device=u.device)
    with torch.no_grad():
        for t in range(args.steps):
            po = obs["policy"] if hasattr(obs, "keys") else obs
            fixed = po[:, FLAG] > 0.5
            since = torch.where(fixed, torch.zeros_like(since), since + 1)
            lastfix = torch.where(fixed.unsqueeze(-1), po[:, FIX] * HALF, lastfix)
            pos = u._local_pos()[:, :2].clone()
            act = policy(obs)
            if t % args.every == 0 and t > 0 and bool(alive.any()):
                a = alive
                rec["in"].append(cap["in"].reshape(-1, n, cap["in"].shape[-1])[-1][a].float())
                rec["h1"].append(cap["h1"].reshape(-1, n, cap["h1"].shape[-1])[-1][a].float())
                rec["pos"].append(pos[a]); rec["lastfix"].append(lastfix[a])
                rec["since"].append(since[a]); rec["env"].append(env_idx[a])
            obs, _, dones, _ = env.step(act)
            policy_nn.reset(dones)
            alive &= ~dones.bool()
            if not bool(alive.any()):
                break
    h_in.remove(); h_h1.remove()
    R = {k: torch.cat(v) for k, v in rec.items()}
    tr, te = (R["env"] % 2 == 0), (R["env"] % 2 == 1)
    gap = R["since"] >= args.gap_steps
    yte = R["pos"][te]
    row = dict(run_dir=run_dir, cell=m["cell"], l2=l2, l1=l1, seed=m["seed"], condition=args.condition,
               n_train=int(tr.sum()), n_test=int(te.sum()), n_test_gap=int((te & gap).sum()))
    row["rmse_mean"] = rmse(yte - R["pos"][tr].mean(0))
    row["rmse_lastfix"] = rmse(R["lastfix"][te] - yte)
    row["rmse_lastfix_gap"] = rmse(R["lastfix"][te & gap] - R["pos"][te & gap])
    var_gap = ((R["pos"][te & gap] - R["pos"][te & gap].mean(0)) ** 2).sum(-1).mean().item()
    for feat in ("in", "h1"):
        err, _ = ridge_rmse(R[feat][tr], R["pos"][tr], R[feat][te], yte, args.ridge)
        g = gap[te]
        row[f"rmse_head_{feat}"] = rmse(err)
        row[f"rmse_head_{feat}_gap"] = rmse(err[g])
        row[f"r2_head_{feat}_gap"] = 1.0 - ((err[g] ** 2).sum(-1).mean().item() / var_gap) if var_gap > 0 else float("nan")
    dte = (R["pos"] - R["lastfix"])[te]
    g = gap[te]
    var_d = ((dte[g] - dte[g].mean(0)) ** 2).sum(-1).mean().item()
    row["rmse_disp_zero_gap"] = rmse(dte[g])
    for feat in ("in", "h1"):
        err, _ = ridge_rmse(R[feat][tr], (R["pos"] - R["lastfix"])[tr], R[feat][te], dte, args.ridge)
        row[f"rmse_disp_{feat}_gap"] = rmse(err[g])
        row[f"r2_disp_{feat}_gap"] = 1.0 - ((err[g] ** 2).sum(-1).mean().item() / var_d) if var_d > 0 else float("nan")
    writer.writerow({k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in row.items()})
    out.flush()
    print(f"[probe] {m['cell']:30s} s{m['seed']}  lastfix_gap {row['rmse_lastfix_gap']:.3f}  "
          f"h1_gap {row['rmse_head_h1_gap']:.3f}  in_gap {row['rmse_head_in_gap']:.3f}  "
          f"R2 disp in/h1 {row['r2_disp_in_gap']:.2f}/{row['r2_disp_h1_gap']:.2f}  n_gap {row['n_test_gap']}",
          flush=True)

out.close()
sys.stdout.flush()
os._exit(0)  # Isaac Sim's own shutdown can hang; results are already written
