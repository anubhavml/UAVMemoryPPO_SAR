"""Isaac Sim videos of trained policies flying the SAME episode layout (rendered, headless with --enable_cameras).

Per agent one MP4 of one episode (environment index --layout of the --num_envs layouts drawn with --seed, i.e. the
same layouts as record_episodes.py with the same --num_envs/--seed), seen from a fixed oblique camera over that arena.
Markers: victims red (not yet confirmed) / green (confirmed), pillars grey, the UAV as a blue sphere (the Crazyflie
itself is ~9 cm and hard to see at arena scale) with a light-blue trail of its recent path.
Also writes grid.mp4: all agents side by side (2 rows x ceil(n/2) columns), each panel labelled.

    python scripts/uav_research/record_video.py --task Isaac-UAV-SAR-Arena12-Direct-v0 --condition t_easy01 \
        --set altitude_limit=4.9 altitude_limit_gain=2.0 --layout 3 --out <dir> --headless --enable_cameras \
        --agents "MLP, PPO@logs/rsl_rl/sar_arena12_mlp_ppo/<run>" ...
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
p.add_argument("--condition", default="t_easy01")
p.add_argument("--set", nargs="*", default=[], help="base env overrides key=value applied before the condition")
p.add_argument("--agents", nargs="+", required=True,
               help="label@<run dir> (uses --checkpoint) or label@<run dir>/model_<k>.pt (that checkpoint)")
p.add_argument("--num_envs", type=int, default=16)
p.add_argument("--seed", type=int, default=4242)
p.add_argument("--layout", type=int, default=0, help="environment index (layout) to film")
p.add_argument("--checkpoint", default="model_1499.pt")
p.add_argument("--no_grid", action="store_true", help="write only the single videos (grid built elsewhere)")
p.add_argument("--speed", type=int, default=2, help="video speed-up (keeps every k-th policy step at 20 fps)")
p.add_argument("--max_s", type=float, default=0.0, help="stop after this many seconds (0 = full episode; for tests)")
p.add_argument("--stochastic", action="store_true",
               help="sample actions from the policy distribution, as during training (default: mean action, as in testing)")
p.add_argument("--out", required=True)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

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
    if not hasattr(env_cfg, k):
        raise SystemExit(f"unknown env setting: {k}")
    setattr(env_cfg, k, v)
env_cfg.debug_vis = False  # victims / pillars are drawn below (so the final frame can show the end state)
env_cfg.scene.env_spacing = 80.0  # neighbouring arenas out of view (layouts are drawn relative to each env origin)
A = float(env_cfg.area_size)
env_cfg.viewer.origin_type = "env"
env_cfg.viewer.env_index = args.layout
env_cfg.viewer.lookat = (0.0, 0.08 * A, 0.6)
env_cfg.viewer.eye = (0.0, -1.2 * A, 1.45 * A)
env_cfg.viewer.resolution = (1280, 720)
genv = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
u = genv.unwrapped
env = RslRlVecEnvWrapper(genv)
n, dev, K, L = u.num_envs, u.device, u.cfg.num_victims, args.layout
TRAIL = 400
marks = VisualizationMarkers(VisualizationMarkersCfg(
    prim_path="/Visuals/UavSar/uav",
    markers={"uav": sim_utils.SphereCfg(radius=0.22, visual_material=sim_utils.PreviewSurfaceCfg(
                 diffuse_color=(0.0, 0.35, 0.9), emissive_color=(0.0, 0.1, 0.4))),
             "trail": sim_utils.SphereCfg(radius=0.06, visual_material=sim_utils.PreviewSurfaceCfg(
                 diffuse_color=(0.35, 0.7, 0.95))),
             "edge": sim_utils.SphereCfg(radius=0.06, visual_material=sim_utils.PreviewSurfaceCfg(
                 diffuse_color=(1.0, 0.8, 0.1))),
             "shadow": sim_utils.CylinderCfg(radius=0.22, height=0.02, axis="Z", visual_material=sim_utils.PreviewSurfaceCfg(
                 diffuse_color=(0.05, 0.15, 0.4))),
             "missing": sim_utils.SphereCfg(radius=0.2, visual_material=sim_utils.PreviewSurfaceCfg(
                 diffuse_color=(1.0, 0.1, 0.1))),
             "found": sim_utils.SphereCfg(radius=0.2, visual_material=sim_utils.PreviewSurfaceCfg(
                 diffuse_color=(0.1, 0.9, 0.1))),
             "pillar": sim_utils.CylinderCfg(radius=env_cfg.obstacle_radius, height=env_cfg.ceiling_altitude, axis="Z",
                                             visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.6)))}))
_s = np.arange(-A / 2, A / 2 + 1e-6, 0.3)
_h = np.full_like(_s, A / 2)
EDGE = np.concatenate([np.stack([_s, -_h], 1), np.stack([_s, _h], 1), np.stack([-_h, _s], 1), np.stack([_h, _s], 1)])
EDGE = np.concatenate([EDGE, np.full((len(EDGE), 1), 0.05)], 1).astype(np.float32)
try:
    font = ImageFont.truetype("DejaVuSans.ttf", 26)
except OSError:
    font = ImageFont.load_default()
os.makedirs(args.out, exist_ok=True)


def draw(pw, trail, victims, found, pillars):
    """all markers of the filmed arena (world frame); victims / pillars given in env-local xy"""
    o = u._terrain.env_origins[L].cpu().numpy()
    vic = np.concatenate([victims + o[:2], np.full((len(victims), 1), 0.2)], 1)
    pil = np.concatenate([pillars + o[:2], np.full((len(pillars), 1), env_cfg.ceiling_altitude / 2)], 1)
    sh = np.array([[pw[0], pw[1], 0.02]])
    pts = np.concatenate([np.array([pw] + trail, np.float32), EDGE + o, sh, vic, pil]).astype(np.float32)
    idx = [0] + [1] * len(trail) + [2] * len(EDGE) + [3] + [5 if f else 4 for f in found] + [6] * len(pil)
    marks.visualize(translations=torch.tensor(pts, device=dev), marker_indices=torch.tensor(idx, device=dev))


def label_frame(img, text, sub):
    im = Image.fromarray(img[..., :3])
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, im.width, 76), fill=(255, 255, 255))
    d.text((14, 6), text, fill=(0, 0, 0), font=font)
    d.text((14, 40), sub, fill=(60, 60, 60), font=font)
    return np.asarray(im)


# capture how the filmed episode ended, just before the env clears its state on reset
final = {}
orig_reset = u._reset_idx


def hooked_reset(env_ids):
    if "on" in final and "end" not in final:
        ids = u._robot._ALL_INDICES if env_ids is None else env_ids
        if L in ids.tolist() and int(u._ep_steps[L]) > 0:
            final["found"] = u._found[L].cpu().numpy().copy()
            final["end"] = ("all found" if bool(u._found[L].all()) else "collision" if bool(u._collided[L]) else
                            "out of bounds" if bool(u._out_of_bounds[L]) else
                            "battery" if bool(u._battery_empty[L]) else "time out")
    return orig_reset(env_ids)


u._reset_idx = hooked_reset
files = {}
for spec in args.agents:
    label, _, what = spec.partition("@")
    ckpt = what if what.endswith(".pt") else os.path.join(what, args.checkpoint)
    what = os.path.dirname(ckpt)
    exp = os.path.basename(os.path.dirname(os.path.normpath(what)))
    l2, l1 = re.sub(r"^(uav_sar|sar_outdoor\d+|sar_indoor\d+|sar_arena\d+(?:randbat|privpos)?)_", "", exp).split("_", 1)
    agent_dict = load_cfg_from_registry(args.task, f"rsl_rl_{l2}_{l1}_cfg_entry_point").to_dict()
    saved = os.path.join(what, "params", "agent.yaml")
    if os.path.exists(saved):
        import yaml
        agent_dict["policy"] = dict(yaml.unsafe_load(open(saved)).get("policy") or agent_dict["policy"])
    runner = ModularOnPolicyRunner(env, agent_dict, log_dir=None, device=dev)
    runner.load(ckpt)
    pol, pol_nn = runner.get_inference_policy(device=dev), runner.alg.policy
    if args.stochastic:  # sampled actions (the env clips them to [-1, 1]), the same RNG seed for every agent
        pol = pol_nn.act
    final.clear()
    torch.manual_seed(args.seed)  # identical layouts for every agent
    env.reset()
    obs = env.get_observations()
    final["on"] = True
    if args.stochastic:  # action-sampling noise, identical start for every agent (mean-action videos unchanged)
        torch.manual_seed(args.seed + 1)
    pol_nn.reset(torch.ones(n, dtype=torch.bool, device=dev))
    f = os.path.join(args.out, re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_") + ".mp4")
    wr = imageio.get_writer(f, fps=20, quality=8, macro_block_size=8)
    trail, nfr, last = [], 0, None
    T = int(u.max_episode_length) + 2
    if args.max_s > 0:
        T = min(T, int(args.max_s / u.step_dt))
    with torch.no_grad():
        for t in range(T):
            pw = u._robot.data.root_pos_w[L].cpu().numpy()
            if t % 2 == 0:
                trail = (trail + [pw.copy()])[-TRAIL:]
            state = (pw.copy(), list(trail), u._victims_xy[L].cpu().numpy().copy(),
                     u._found[L].cpu().numpy().copy(), u._obstacles_xy[L].cpu().numpy().copy())
            draw(*state)
            if t % args.speed == 0:
                fr = env.unwrapped.render()
                if fr is not None and fr.size:
                    last = fr
                    wr.append_data(label_frame(fr, label, f"t = {t * u.step_dt:5.1f} s   victims confirmed "
                                                          f"{int(u._found[L].sum())}/{K}"))
                    nfr += 1
            obs, _, dones, _ = env.step(pol(obs))
            pol_nn.reset(dones)
            if bool(dones[L]):
                break
    end = final.get("end", "time out")
    if last is not None:
        pw, tr, vx, fd, px = state
        draw(pw, tr, vx, final.get("found", fd), px)  # end state of the filmed episode (the env has already reset)
        for _ in range(15):  # with cameras on, env.render() does not render by itself (rendering happens in step); RTX blends frames, so render a few
            u.sim.render()
            fr = env.unwrapped.render()
        fin = label_frame(fr if fr is not None and fr.size else last, label,
                          f"episode ended: {end}  (t = {(t + 1) * u.step_dt:.1f} s, "
                          f"{int(final.get('found', fd).sum())}/{K} confirmed)")
        for _ in range(40):
            wr.append_data(fin)
    wr.close()
    files[label] = f
    print(f"[video] {label:30s} frames={nfr} end={end} -> {f}", flush=True)

# side-by-side grid (half-resolution panels), streamed from the per-agent files
labels = list(files)
if len(labels) > 1 and not args.no_grid:
    cols = (len(labels) + 1) // 2
    rows = 2
    h, w = 360, 640
    readers = {k: iter(imageio.get_reader(v)) for k, v in files.items()}
    lastf = {k: np.full((h, w, 3), 255, np.uint8) for k in labels}
    wr = imageio.get_writer(os.path.join(args.out, "grid.mp4"), fps=20, quality=8, macro_block_size=8)
    T = 0
    while True:
        alive = False
        for k in labels:
            try:
                lastf[k] = np.asarray(Image.fromarray(next(readers[k])).resize((w, h)))
                alive = True
            except StopIteration:
                pass
        if not alive:
            break
        canvas = np.full((rows * h, cols * w, 3), 255, np.uint8)
        for j, k in enumerate(labels):
            r, c = divmod(j, cols)
            canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = lastf[k]
        wr.append_data(canvas)
        T += 1
    wr.close()
    print(f"[video] grid.mp4 {rows}x{cols} frames={T}", flush=True)

sys.stdout.flush()
os._exit(0)
