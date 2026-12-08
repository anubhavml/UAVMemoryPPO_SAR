"""Isaac Sim still frames for Fig. 1 (panel a): one policy, one episode, the UAV drawn as an ENLARGED Crazyflie model.

Same scene, layouts and camera as record_video.py (fixed oblique camera over the filmed arena, victims red / green,
pillar markers grey, yellow area edge, light-blue trail, dark-blue ground shadow), but
  * the UAV marker is the Crazyflie USD itself (cf2x.usd, the robot asset of the task), scaled by --uav_scale and
    posed with the simulated attitude of the UAV, instead of the blue sphere (the real model is ~9 cm wide, a few
    pixels at arena scale, so it is drawn enlarged; the figure caption has to say so);
  * no header bar, higher resolution (--res), PNG output;
  * at each requested step (--steps, policy steps of 0.05 s) one PNG per scale in --uav_scale, plus a JSON with the
    exact state (UAV position / quaternion, victims, confirmed flags, pillars, env origin, camera) for the overlays
    drawn by make_fig1_combined.py.
Simulation only; one process = one task x one condition x one policy.

    python scripts/uav_research/record_fig1_frame.py --condition t_mod06 --set altitude_limit=4.9 altitude_limit_gain=2.0 \
        --layout 5 --steps 412 --uav_scale 12 16 20 --res 2560 1440 \
        --agent logs/rsl_rl/sar_arena12_gru_dualclip_lamsched/<run folder of seed 1> \
        --out logs/analysis/fig1_frame --headless --enable_cameras
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "reinforcement_learning", "rsl_rl"))
sys.path.insert(0, os.path.dirname(__file__))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--task", default="Isaac-UAV-SAR-Arena12-Direct-v0")
p.add_argument("--condition", default="t_mod06")
p.add_argument("--set", nargs="*", default=[], help="base env overrides key=value applied before the condition")
p.add_argument("--agent", required=True, help="run dir")
p.add_argument("--num_envs", type=int, default=16)
p.add_argument("--seed", type=int, default=4242)
p.add_argument("--layout", type=int, default=5)
p.add_argument("--checkpoint", default="model_1499.pt")
p.add_argument("--steps", type=int, nargs="+", default=[412], help="policy steps to capture (last frame if the episode ends first)")
p.add_argument("--uav_scale", type=float, nargs="+", default=[16.0])
p.add_argument("--res", type=int, nargs=2, default=[2560, 1440])
p.add_argument("--settle", type=int, default=24, help="extra renders per still (RTX accumulates over frames)")
p.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from pxr import UsdPhysics  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab_tasks  # noqa: E402, F401
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from isaacsim.core.utils.stage import get_current_stage  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry, parse_env_cfg  # noqa: E402

from evaluate_conditions import CONDITIONS, parse_value  # noqa: E402
from runners.modular_runner import ModularOnPolicyRunner  # noqa: E402

env_cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
for k, v in {**{k: parse_value(v) for k, v in (x.split("=", 1) for x in args.set)},
             **CONDITIONS[args.condition]}.items():
    if not hasattr(env_cfg, k):
        raise SystemExit(f"unknown env setting: {k}")
    setattr(env_cfg, k, v)
env_cfg.debug_vis = False
env_cfg.scene.env_spacing = 80.0
A = float(env_cfg.area_size)
env_cfg.viewer.origin_type = "env"
env_cfg.viewer.env_index = args.layout
env_cfg.viewer.lookat = (0.0, 0.08 * A, 0.6)
env_cfg.viewer.eye = (0.0, -1.2 * A, 1.45 * A)
env_cfg.viewer.resolution = tuple(args.res)
CF_USD = env_cfg.robot.spawn.usd_path  # the task's own Crazyflie asset
genv = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
u = genv.unwrapped
env = RslRlVecEnvWrapper(genv)
n, dev, K, L = u.num_envs, u.device, u.cfg.num_victims, args.layout
TRAIL = 400
mat = sim_utils.PreviewSurfaceCfg
marks = VisualizationMarkers(VisualizationMarkersCfg(
    prim_path="/Visuals/UavSar/fig1",
    markers={"uav": sim_utils.UsdFileCfg(usd_path=CF_USD, scale=(1.0, 1.0, 1.0)),
             "trail": sim_utils.SphereCfg(radius=0.06, visual_material=mat(diffuse_color=(0.35, 0.7, 0.95))),
             "edge": sim_utils.SphereCfg(radius=0.06, visual_material=mat(diffuse_color=(1.0, 0.8, 0.1))),
             "shadow": sim_utils.CylinderCfg(radius=0.22, height=0.02, axis="Z",
                                             visual_material=mat(diffuse_color=(0.05, 0.15, 0.4))),
             "missing": sim_utils.SphereCfg(radius=0.2, visual_material=mat(diffuse_color=(1.0, 0.1, 0.1))),
             "found": sim_utils.SphereCfg(radius=0.2, visual_material=mat(diffuse_color=(0.1, 0.9, 0.1))),
             "pillar": sim_utils.CylinderCfg(radius=env_cfg.obstacle_radius, height=env_cfg.ceiling_altitude, axis="Z",
                                             visual_material=mat(diffuse_color=(0.6, 0.6, 0.6)))}))
# the marker copy of the Crazyflie must never collide with anything (the markers' own processing removes the rigid
# body / articulation APIs, not the collision API of its meshes)
_stack, _nc = [get_current_stage().GetPrimAtPath("/Visuals/UavSar/fig1")], 0
while _stack:
    _q = _stack.pop()
    if _q.HasAPI(UsdPhysics.CollisionAPI):
        _q.RemoveAPI(UsdPhysics.CollisionAPI)
        _nc += 1
    _stack.extend(_q.GetAllChildren())
print(f"[fig1] removed the collision API from {_nc} marker prims", flush=True)
_s = np.arange(-A / 2, A / 2 + 1e-6, 0.3)
_h = np.full_like(_s, A / 2)
EDGE = np.concatenate([np.stack([_s, -_h], 1), np.stack([_s, _h], 1), np.stack([-_h, _s], 1), np.stack([_h, _s], 1)])
EDGE = np.concatenate([EDGE, np.full((len(EDGE), 1), 0.05)], 1).astype(np.float32)
os.makedirs(args.out, exist_ok=True)


def draw(pw, qw, trail, victims, found, pillars, scale):
    o = u._terrain.env_origins[L].cpu().numpy()
    vic = np.concatenate([victims + o[:2], np.full((len(victims), 1), 0.2)], 1)
    pil = np.concatenate([pillars + o[:2], np.full((len(pillars), 1), env_cfg.ceiling_altitude / 2)], 1)
    sh = np.array([[pw[0], pw[1], 0.02]])
    pts = np.concatenate([np.array([pw] + trail, np.float32), EDGE + o, sh, vic, pil]).astype(np.float32)
    idx = [0] + [1] * len(trail) + [2] * len(EDGE) + [3] + [5 if f else 4 for f in found] + [6] * len(pil)
    quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (len(pts), 1))
    quat[0] = qw
    sc = np.ones((len(pts), 3), np.float32)
    sc[0] = scale
    marks.visualize(translations=torch.tensor(pts, device=dev), orientations=torch.tensor(quat, device=dev),
                    scales=torch.tensor(sc, device=dev), marker_indices=torch.tensor(idx, device=dev))


def still(state, tag, t):
    o = u._terrain.env_origins[L].cpu().numpy()
    pw, qw, trail, vic, found, pil = state
    meta = dict(task=args.task, condition=args.condition, set=args.set, agent=args.agent, seed=args.seed, layout=L,
                step=t, t_s=t * u.step_dt, uav_pos_w=pw.tolist(), uav_quat_wxyz=qw.tolist(),
                uav_pos_local=(pw - o).tolist(), env_origin=o.tolist(), victims_local=vic.tolist(),
                found=[bool(x) for x in found], pillars_local=pil.tolist(), trail_local=[(x - o).tolist() for x in trail],
                camera=dict(eye_local=list(env_cfg.viewer.eye), lookat_local=list(env_cfg.viewer.lookat),
                            res=list(args.res), hfov_deg=None), uav_scales=args.uav_scale, usd=CF_USD)
    for sc in args.uav_scale:
        draw(pw, qw, trail, vic, found, pil, sc)
        fr = None
        for _ in range(args.settle):
            u.sim.render()
            fr = env.unwrapped.render()
        f = os.path.join(args.out, f"{tag}_scale{sc:g}.png")
        Image.fromarray(fr[..., :3]).save(f)
        print(f"[fig1] {f}", flush=True)
    json.dump(meta, open(os.path.join(args.out, f"{tag}.json"), "w"), indent=1)


exp = os.path.basename(os.path.dirname(os.path.normpath(args.agent)))
l2, l1 = re.sub(r"^(uav_sar|sar_outdoor\d+|sar_indoor\d+|sar_arena\d+(?:randbat|privpos|estpos)?)_", "", exp).split("_", 1)
agent_dict = load_cfg_from_registry(args.task, f"rsl_rl_{l2}_{l1}_cfg_entry_point").to_dict()
saved = os.path.join(args.agent, "params", "agent.yaml")
if os.path.exists(saved):
    import yaml
    agent_dict["policy"] = dict(yaml.unsafe_load(open(saved)).get("policy") or agent_dict["policy"])
runner = ModularOnPolicyRunner(env, agent_dict, log_dir=None, device=dev)
runner.load(os.path.join(args.agent, args.checkpoint))
pol, pol_nn = runner.get_inference_policy(device=dev), runner.alg.policy
torch.manual_seed(args.seed)  # identical layouts to record_episodes.py / record_video.py
env.reset()
obs = env.get_observations()
pol_nn.reset(torch.ones(n, dtype=torch.bool, device=dev))
trail, todo, state = [], sorted(args.steps), None
T = int(u.max_episode_length) + 2
with torch.no_grad():
    for t in range(T):
        pw = u._robot.data.root_pos_w[L].cpu().numpy()
        qw = u._robot.data.root_quat_w[L].cpu().numpy()
        if t % 2 == 0:
            trail = (trail + [pw.copy()])[-TRAIL:]
        state = (pw.copy(), qw.copy(), list(trail), u._victims_xy[L].cpu().numpy().copy(),
                 u._found[L].cpu().numpy().copy(), u._obstacles_xy[L].cpu().numpy().copy())
        if todo and t == todo[0]:
            still(state, f"step{t:04d}", t)
            todo.pop(0)
            if not todo:
                break
        obs, _, dones, _ = env.step(pol(obs))
        pol_nn.reset(dones)
        if bool(dones[L]):
            break
if todo and state is not None:  # episode ended before the requested step: last state before the reset
    still(state, f"step{t:04d}_last", t)
sys.stdout.flush()
os._exit(0)
