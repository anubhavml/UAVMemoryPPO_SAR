"""Close-up stills of the Crazyflie flying a trained policy in Isaac Sim (for the paper's overview figure).

Flies one agent on one layout (same layouts as record_video.py for the same --num_envs/--seed) and, at the given times,
renders the scene from several camera offsets around the vehicle. Victims (red = not yet confirmed, green = confirmed),
pillars and the recent path are drawn as markers, smaller than in the videos so the vehicle stays the main object.

    python scripts/uav_research/render_closeup.py --task Isaac-UAV-SAR-Arena12-Direct-v0 --condition t_mod06 \
        --set altitude_limit=4.9 altitude_limit_gain=2.0 --layout 5 --agent <run dir> --out <dir> --headless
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
p.add_argument("--task", default="Isaac-UAV-SAR-Arena12-Direct-v0")
p.add_argument("--condition", default="t_mod06")
p.add_argument("--set", nargs="*", default=[])
p.add_argument("--agent", required=True, help="run dir")
p.add_argument("--num_envs", type=int, default=16)
p.add_argument("--seed", type=int, default=4242)
p.add_argument("--layout", type=int, default=5)
p.add_argument("--checkpoint", default="model_1499.pt")
p.add_argument("--times", type=float, nargs="+", default=[6.0, 9.0, 12.0, 15.0, 18.0, 21.0])
p.add_argument("--res", type=int, nargs=2, default=[1920, 1080])
p.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab_tasks  # noqa: E402, F401
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402

from evaluate_conditions import CONDITIONS, parse_value  # noqa: E402
from runners.modular_runner import ModularOnPolicyRunner  # noqa: E402

env_cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
for k, v in {**{k: parse_value(v) for k, v in (x.split("=", 1) for x in args.set)},
             **CONDITIONS[args.condition]}.items():
    setattr(env_cfg, k, v)
env_cfg.debug_vis = False
env_cfg.scene.env_spacing = 80.0
A = float(env_cfg.area_size)
L = args.layout
env_cfg.viewer.origin_type = "env"
env_cfg.viewer.env_index = L
env_cfg.viewer.eye = (0.0, -1.2 * A, 1.45 * A)
env_cfg.viewer.lookat = (0.0, 0.0, 0.6)
env_cfg.viewer.resolution = tuple(args.res)
genv = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
u = genv.unwrapped
env = RslRlVecEnvWrapper(genv)
dev = u.device
marks = VisualizationMarkers(VisualizationMarkersCfg(
    prim_path="/Visuals/UavSar/closeup",
    markers={"trail": sim_utils.SphereCfg(radius=0.03, visual_material=sim_utils.PreviewSurfaceCfg(
                 diffuse_color=(0.35, 0.75, 1.0), emissive_color=(0.05, 0.25, 0.45))),
             "missing": sim_utils.SphereCfg(radius=0.12, visual_material=sim_utils.PreviewSurfaceCfg(
                 diffuse_color=(1.0, 0.15, 0.1), emissive_color=(0.35, 0.02, 0.0))),
             "found": sim_utils.SphereCfg(radius=0.12, visual_material=sim_utils.PreviewSurfaceCfg(
                 diffuse_color=(0.1, 0.9, 0.2), emissive_color=(0.0, 0.3, 0.05))),
             "pillar": sim_utils.CylinderCfg(radius=env_cfg.obstacle_radius, height=env_cfg.ceiling_altitude, axis="Z",
                                             visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.75, 0.75, 0.78)))}))


def draw(trail, victims, found, pillars):
    o = u._terrain.env_origins[L].cpu().numpy()
    vic = np.concatenate([victims + o[:2], np.full((len(victims), 1), 0.12)], 1)
    pil = np.concatenate([pillars + o[:2], np.full((len(pillars), 1), env_cfg.ceiling_altitude / 2)], 1)
    tr = np.asarray(trail, np.float32).reshape(-1, 3).copy()
    tr[:, 2] = 0.02  # path drawn as a ground track, so it never blocks the camera
    pts = [tr, vic, pil]
    idx = [0] * len(trail) + [2 if f else 1 for f in found] + [3] * len(pil)
    marks.visualize(translations=torch.tensor(np.concatenate(pts).astype(np.float32), device=dev),
                    marker_indices=torch.tensor(idx, device=dev))


# camera offsets (m) from the vehicle: (eye offset, look-at offset), env-local frame
VIEWS = {"top_back": ((-0.22, -0.38, 0.42), (0.05, 0.12, -0.35)),
         "top_back_far": ((-0.45, -0.8, 0.85), (0.1, 0.3, -0.9)),
         "orbit_low": ((-0.38, -0.38, 0.10), (0.35, 0.35, -0.3)),
         "high_oblique": ((-0.9, -1.5, 1.4), (0.4, 0.8, -2.2))}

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
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed)
env.reset()
obs = env.get_observations()
pol_nn.reset(torch.ones(u.num_envs, dtype=torch.bool, device=dev))
steps = {int(round(t / u.step_dt)) for t in args.times}
trail = []
with torch.no_grad():
    for t in range(max(steps) + 1):
        pw = u._robot.data.root_pos_w[L].cpu().numpy()
        trail = (trail + [pw.copy()])[-600:]
        if t in steps:
            o = u._terrain.env_origins[L].cpu().numpy()
            loc = pw - o
            draw(trail[::2], u._victims_xy[L].cpu().numpy(), u._found[L].cpu().numpy(),
                 u._obstacles_xy[L].cpu().numpy())
            pil_l = u._obstacles_xy[L].cpu().numpy()
            for name, (eo, lo) in VIEWS.items():
                eye = loc + np.array(eo)
                if np.min(np.linalg.norm(pil_l - eye[:2], axis=1)) < env_cfg.obstacle_radius + 0.15:
                    print(f"[still] skip {name} at t={t * u.step_dt:.1f}: camera inside a pillar", flush=True)
                    continue
                u.viewport_camera_controller.update_view_location(eye=tuple(loc + np.array(eo)),
                                                                  lookat=tuple(loc + np.array(lo)))
                for _ in range(60):  # let RTX converge
                    u.sim.render()
                fr = env.unwrapped.render()
                f = os.path.join(args.out, f"closeup_t{t * u.step_dt:04.1f}_{name}.png")
                Image.fromarray(fr[..., :3]).save(f)
                print(f"[still] {f}  alt={loc[2]:.2f} m  found={int(u._found[L].sum())}", flush=True)
        obs, _, dones, _ = env.step(pol(obs))
        pol_nn.reset(dones)
        if bool(dones[L]):
            print(f"[still] episode ended at t={t * u.step_dt:.1f} s", flush=True)
            break
env.close()
app.close()
