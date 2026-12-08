"""Record full trajectories of policies and classical baselines on the SAME episode layouts, headless.
Tasks: 12 m (default), outdoor, and the indoor building (Isaac-UAV-SAR-Indoor15-Direct-v0: walls, debris, tables, doors
and the two-point victims are saved too; use --checkpoint model_749.pt for its 750-iteration runs).

Per agent an .npz with, for each env's FIRST episode and every policy step: true position, detection flag and the
world point the detection points at, victims found so far, plus the layout (victims, pillars, home) and how the
episode ended. plot_episodes.py turns these into top-down maps and animations.
One process = one task (the FS8 policies need Isaac-UAV-SAR-FS8-Direct-v0, so run them in a second process).

    python scripts/uav_research/record_episodes.py --out logs/analysis/episode_maps/raw --headless \
        --agents "B1_lawnmower@lawnmower:altitude=4.5,..." "mlp_ppo@logs/rsl_rl/uav_sar_mlp_ppo/<run>"
"""

from __future__ import annotations

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reinforcement_learning", "rsl_rl"))
sys.path.insert(0, os.path.dirname(__file__))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--task", default="Isaac-UAV-SAR-Direct-v0")
p.add_argument("--condition", default="nominal", help="test condition from evaluate_conditions.CONDITIONS")
p.add_argument("--set", nargs="*", default=[], help="base env overrides key=value applied before the condition "
               "(e.g. altitude_limit=4.9 altitude_limit_gain=2.0)")
p.add_argument("--agents", nargs="+", required=True, help="label@<run dir> (policy) or label@kind:params (baseline)")
p.add_argument("--num_envs", type=int, default=16)
p.add_argument("--seed", type=int, default=4242)
p.add_argument("--checkpoint", default="model_1499.pt")
p.add_argument("--out", required=True)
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
from sar_baselines import BaselineCfg, SarBaseline  # noqa: E402

env_cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
env_cfg.debug_vis = False
for k, v in {**{k: parse_value(v) for k, v in (x.split("=", 1) for x in args.set)},
             **CONDITIONS[args.condition]}.items():
    if not hasattr(env_cfg, k):
        raise SystemExit(f"unknown env setting: {k}")
    setattr(env_cfg, k, v)
genv = gym.make(args.task, cfg=env_cfg)
u = genv.unwrapped
n, dev, K = u.num_envs, u.device, u.cfg.num_victims
INDOOR = hasattr(u, "_victim_room")
# capture each env's final state just before the env clears it on reset
final = {}
orig_reset = u._reset_idx


def hooked_reset(env_ids):
    if "on" in final:
        ids = u._robot._ALL_INDICES if env_ids is None else env_ids
        for i in ids.tolist():
            if i not in final and int(u._ep_steps[i]) > 0:
                final[i] = dict(found=u._found[i].cpu().numpy().copy(), coll=bool(u._collided[i]),
                                oob=bool(u._out_of_bounds[i]), batt=bool(u._battery_empty[i]),
                                rooms=u._rooms_visited[i].cpu().numpy().copy() if INDOOR else None)
    return orig_reset(env_ids)


u._reset_idx = hooked_reset
env = RslRlVecEnvWrapper(genv)
os.makedirs(args.out, exist_ok=True)

for spec in args.agents:
    label, _, what = spec.partition("@")
    final.clear()
    torch.manual_seed(args.seed)  # identical layouts for every agent
    env.reset()
    obs = env.get_observations()
    final["on"] = True
    if os.path.isdir(what):  # trained policy
        exp = os.path.basename(os.path.dirname(what))
        l2, l1 = re.sub(r"^(uav_sar|sar_outdoor\d+|sar_indoor\d+|sar_arena\d+(?:randbat|privpos)?)_", "", exp).split("_", 1)
        agent_cfg = load_cfg_from_registry(args.task.replace("-FS8", ""), f"rsl_rl_{l2}_{l1}_cfg_entry_point")
        agent_dict = agent_cfg.to_dict()
        saved = os.path.join(what, "params", "agent.yaml")  # the network the run was trained with
        if os.path.exists(saved):
            import yaml
            agent_dict["policy"] = dict(yaml.unsafe_load(open(saved)).get("policy") or agent_dict["policy"])
        runner = ModularOnPolicyRunner(env, agent_dict, log_dir=None, device=dev)
        runner.load(os.path.join(what, args.checkpoint))
        pol, pol_nn = runner.get_inference_policy(device=dev), runner.alg.policy
        pol_nn.reset(torch.ones(n, dtype=torch.bool, device=dev))
        act_fn, ctrl = (lambda o: pol(o)), None
    else:  # classical baseline
        kind, _, kv = what.partition(":")
        params = {k: parse_value(v) for k, v in (s.split("=", 1) for s in kv.split(",") if s)}
        ctrl = SarBaseline(BaselineCfg(kind=kind, **params), u.cfg, n, dev, u.step_dt)
        act_fn = lambda o: ctrl.act(o["policy"] if not torch.is_tensor(o) else o,
                                    true_pos=u._local_pos() if kind == "lawnmower_priv" else None,
                                    true_obstacles=u._obstacles_xy,
                                    true_obstacles_ok=(u._obs_on & (u._obs_h > u._local_pos()[:, 2:3] - 2.0))
                                    if hasattr(u, "_obs_on") else None)
    layout = dict(victims=u._victims_xy.cpu().numpy().copy(), pillars=u._obstacles_xy.cpu().numpy().copy(),
                  home=u._home_w.cpu().numpy().copy())
    if INDOOR:  # building geometry (inactive slots: NaN pillars / box_on False)
        pil = u._pillars.cpu().numpy().copy()
        pil[~u._pillar_on.cpu().numpy()] = np.nan
        layout.update(pillars=pil, boxes=u._boxes.cpu().numpy().copy(), box_on=u._box_on.cpu().numpy().copy(),
                      box_kind=u._box_kind.cpu().numpy().copy(), victim_pts=u._victim_pts[..., :2].cpu().numpy().copy(),
                      under_table=u._under_table.cpu().numpy().copy(), doors=u._doors.cpu().numpy().copy(),
                      door_on=u._door_on.cpu().numpy().copy(), victim_room=u._victim_room.cpu().numpy().copy(),
                      n_rooms=np.where(u._layout_kind.cpu().numpy() == 0, 2, 3), ceiling=u.cfg.ceiling_altitude)
    T = int(u.max_episode_length) + 2
    pos = np.full((T, n, 3), np.nan, np.float32)
    det = np.zeros((T, n), bool)
    det_xy = np.full((T, n, 2), np.nan, np.float32)
    found = np.zeros((T, n, K), bool)
    est = np.full((T, n, 2), np.nan, np.float32)
    end = np.array([""] * n, dtype=object)
    rooms = np.zeros((n, 3), bool)  # indoor: rooms entered during the episode (room 0 = start room)
    done = np.zeros(n, bool)
    with torch.no_grad():
        for t in range(T):
            p_ = u._local_pos().cpu().numpy()
            pos[t, ~done] = p_[~done]
            if ctrl is not None:
                est[t, ~done] = ctrl.est.cpu().numpy()[~done]
            a = act_fn(obs)
            obs, _, dones, _ = env.step(a)
            if ctrl is None:
                pol_nn.reset(dones)
            d = u._detection_obs.cpu().numpy()
            fl = d[:, 0] > 0.5
            alive = ~done
            det[t, alive] = fl[alive]
            dxy = p_[:, :2] + d[:, 1:3] * u.cfg.range_sensor_max
            det_xy[t, alive & fl] = dxy[alive & fl]
            dn = dones.cpu().numpy().astype(bool)
            f = u._found.cpu().numpy()
            found[t, alive & ~dn] = f[alive & ~dn]
            for i in np.nonzero(alive & dn)[0]:
                fin = final.get(int(i))
                found[t, i] = fin["found"]
                if fin["rooms"] is not None:
                    rooms[i] = fin["rooms"]
                end[i] = ("all found" if fin["found"].all() else "collision" if fin["coll"] else
                          "out of bounds" if fin["oob"] else "battery" if fin["batt"] else "time out")
            done |= dn
            if done.all():
                break
    np.savez_compressed(os.path.join(args.out, f"{label}.npz"), pos=pos[: t + 1], det=det[: t + 1],
                        det_xy=det_xy[: t + 1], found=found[: t + 1], est=est[: t + 1], end=end.astype(str), rooms=rooms,
                        step_dt=u.step_dt, area=u.cfg.area_size, fov_deg=u.cfg.sensor_half_fov_deg,
                        condition=args.condition, spec=what, **layout)
    print(f"[rec] {label:28s} steps={t + 1} ends={dict(zip(*np.unique(end.astype(str), return_counts=True)))}",
          flush=True)

sys.stdout.flush()
os._exit(0)
