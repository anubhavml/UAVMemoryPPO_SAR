# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""UAV search-and-rescue as a POMDP (direct workflow).

A Crazyflie searches a square area for victims it cannot see directly. The task is built so the
optimal action depends on information that is NOT in the current observation:

Removed (never observed)          | What the recurrent state h_t has to carry instead
----------------------------------|---------------------------------------------------
victim positions                  | victim posterior from past (noisy, missed, false) detections
visited / coverage map            | which parts of the area have already been searched
true global pose (GNSS-denied)    | dead-reckoned position between intermittent position fixes
wind                              | a wind estimate, from the gap between commanded and actual velocity
victims already found             | which detections are already-found victims
confirmation progress             | how many (spaced) detections each candidate location already has
sensor state                      | whether an empty detection channel means "nothing here" or "dropout"

Added: FoV-limited stochastic detection (range/altitude-dependent miss rate + false positives),
Markov sensor dropout (unflagged), localisation drift, battery (observed) with termination,
unobserved Ornstein-Uhlenbeck wind, observation delay, and analytic cylindrical obstacles sensed
by an 8-beam planar range sensor.

The critic sees the same observation as the actor (no privileged state); only the REWARD uses
ground truth (victims found, cells covered).

Actuation abstraction (state this in the paper): the policy commands a world-frame velocity. A
built-in velocity loop turns it into a world-frame force on the body (bounded by the thrust-to-
weight ratio), and a PD loop holds the attitude level and the heading at zero. Gravity, wind,
inertia and the force limit are simulated by PhysX; rotor and attitude dynamics are not. This is a
simplified multirotor model, not flight-controller-in-the-loop.
"""

from __future__ import annotations

import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, wrap_to_pi

from isaaclab_assets import CRAZYFLIE_CFG  # isort: skip

from isaaclab_tasks.direct.uav_rl_common.obs_history import ObsHistory


def base_obs_dim(cfg: "UavSarEnvCfg") -> int:
    """Per-step observation size (before delay / frame stacking):
    velocity_w 3 (noisy, / max speed) | position_fix_xy 2 (/ (area/2); zeros between fixes) | fix_flag 1
    | altitude 1 (/ altitude_max)
    | battery 1 | detection 4 ([flag, dx, dy, strength]; zeros = nothing OR unflagged dropout)
    | range beams (1 = free) | last_action 3 | extra_obs_dim (outdoor: downward clearance)
    """
    return 3 + 2 + 1 + 1 + 1 + 4 + cfg.range_sensor_beams + 3 + getattr(cfg, "extra_obs_dim", 0)


def privileged_obs_dim(cfg: "UavSarEnvCfg") -> int:
    """Extra ground-truth inputs of the privileged ceiling variants (appended after the normal observation):
    "pos": true xy 2 | "state": true xy 2, wind xy 2, victim offsets 2K (zeros once found), found K,
    confirmation progress K, sensor dropout 1, coverage map (area/cell)^2."""
    if cfg.privileged_obs in ("pos", "estpos"):
        return 2
    if cfg.privileged_obs == "state":
        cells = int(round(cfg.area_size / cfg.coverage_cell_size)) ** 2
        return 2 + 2 + 4 * cfg.num_victims + 1 + cells
    return 0


@configclass
class UavSarEnvCfg(DirectRLEnvCfg):
    # env
    episode_length_s = 60.0
    decimation = 5  # 100 Hz physics, 20 Hz policy
    action_space = 3  # commanded world-frame velocity (vx, vy, vz) in [-1, 1]
    observation_space = 23  # recomputed in UavSarEnv.__init__ (base_obs_dim x frame_stack)
    state_space = 0
    debug_vis = True

    sim: SimulationCfg = SimulationCfg(
        dt=1 / 100,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
        ),
    )
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
        ),
        debug_vis=False,
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=18.0, replicate_physics=True)
    robot: ArticulationCfg = CRAZYFLIE_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    # search area (square centred on the env origin)
    area_size = 12.0
    out_of_area_margin = 1.0  # terminate beyond area/2 + margin
    crash_altitude = 0.3
    ceiling_altitude = 5.0
    altitude_max = 4.5  # observation normaliser
    spawn_altitude = 1.5
    home_offset_y = -5.0  # home = (0, home_offset_y) + U(-0.5, 0.5) in x
    coverage_cell_size = 1.0

    # victims
    num_victims = 3
    victim_min_dist_from_home = 2.0
    # detect-then-confirm: a victim is found after this many true detections, counted at most once
    # per cooldown window, so a single pass rarely suffices and candidates must be revisited/loitered
    victim_confirm_detections = 3
    victim_confirm_cooldown_steps = 20  # 1 s

    # downward detection sensor
    sensor_half_fov_deg = 35.0
    detect_prob_max = 0.8
    detect_altitude_ref = 1.0  # detection prob decays linearly above this altitude ...
    detect_altitude_decay = 0.15  # ... by this fraction per metre (floored at 0.3 x)
    false_positive_prob = 0.02
    detection_pos_noise = 0.2
    dropout_start_prob = 0.01  # per step; dropout is NOT flagged in the observation
    dropout_end_prob = 0.1

    # localisation (GNSS-denied)
    # position_fix_interval = 1: continuous drifting odometry every step (bias random walk + noise).
    # position_fix_interval = N > 1: an absolute fix (UWB / landmark) every N steps only, zeros and
    # fix_flag = 0 in between, so position must be dead-reckoned from velocity (needs memory).
    # position_fix_interval = 0: an absolute fix after a random gap of fix_gap_s, or with probability
    # fix_blackout_prob a blackout of fix_blackout_s (the indoor task's schedule; Isaac-UAV-SAR-Arena12-Direct-v0).
    position_fix_interval = 40  # 2 s at 20 Hz
    fix_gap_s = (1.0, 3.0)
    fix_blackout_prob = 0.1
    fix_blackout_s = (4.0, 6.0)
    position_fix_noise_std = 0.1
    odom_drift_std = 0.01  # used only when position_fix_interval == 1
    odom_noise_std = 0.05  # used only when position_fix_interval == 1
    altimeter_noise_std = 0.02
    velocity_noise_std = 0.05

    # obstacles (analytic vertical cylinders)
    num_obstacles = 4
    obstacle_radius = 0.3
    obstacle_min_dist_from_home = 2.0
    drone_radius = 0.1
    range_sensor_beams = 8
    range_sensor_max = 3.0
    range_noise_std = 0.02

    # wind: unobserved horizontal OU force
    wind_std_frac_of_weight = 0.1
    wind_time_constant_s = 5.0

    # battery
    battery_endurance_s = 50.0  # at hover; drain scales with 0.5 + 0.5 * |F| / weight
    # (min, max) s: per-episode battery endurance drawn log-uniformly, replacing battery_endurance_s (None = off, the
    # trained/evaluated setting); for the random-battery pilot (UavSarArena12RandBatteryEnvCfg)
    battery_endurance_range: tuple[float, float] | None = None

    # observation pipeline
    obs_delay_steps = 1
    frame_stack = 1
    # "" (default, the trained/evaluated task), "pos" or "state": privileged ceiling variants only
    privileged_obs = ""

    # actuation
    # "norm": the horizontal speed command is capped by its magnitude at max_speed_xy (a real speed limit, e.g. PX4
    # MPC_XY_VEL_MAX). "axis": legacy per-axis cap, which allows up to sqrt(2) x max_speed_xy on diagonals; every policy
    # trained before this change (earlier grid, ceilings, outdoor screening v1-v3) was trained with "axis".
    speed_limit = "norm"
    max_speed_xy = 2.0
    max_speed_z = 1.0
    # test-time altitude limiter (flight-controller maximum-altitude limit; off = 0.0, which is how
    # every policy was trained): the commanded climb speed is capped at altitude_limit_gain * (altitude_limit - alt),
    # so the drone settles at altitude_limit without crossing ceiling_altitude; descending is never limited
    altitude_limit = 0.0
    altitude_limit_gain = 2.0  # 1/s
    velocity_gain = 4.0  # 1/s
    thrust_to_weight = 1.9
    attitude_natural_freq = 20.0  # rad/s
    attitude_damping = 1.0

    # rewards
    rew_victim_found = 10.0
    rew_victim_detection = 1.0  # per counted detection of a not-yet-confirmed victim
    rew_all_found = 10.0
    rew_new_cell = 0.2
    rew_collision = -10.0
    rew_out_of_bounds = -10.0
    rew_action_rate = -0.01


@configclass
class UavSarArena12EnvCfg(UavSarEnvCfg):
    """12 m arena (same layout, victims, mission and battery) with the indoor task's localisation: absolute fixes
    after random 1-3 s gaps, 10 % of gaps a 4-6 s blackout (Isaac-UAV-SAR-Arena12-Direct-v0, rerun)."""

    position_fix_interval = 0


@configclass
class UavSarArena12RandBatteryEnvCfg(UavSarArena12EnvCfg):
    """Random-battery pilot: Arena12 with the battery endurance drawn log-uniformly per episode from
    50-360 s (every battery of the 12 m and 15 m tests), so the battery level no longer tells the time since take-off.
    The time limit (370 s) is never reached before the battery is empty, as in the 60 s / 50 s training setting."""

    battery_endurance_range = (50.0, 360.0)
    episode_length_s = 370.0


@configclass
class UavSarArena12FS120EnvCfg(UavSarArena12EnvCfg):
    """Control set 1: the Arena12 task with the last 120 observations stacked (6 s at 20 Hz), a
    memoryless MLP whose input window covers every position-fix gap of training, including the 4-6 s blackouts, and
    the 2-6 s gaps of the hardest tests (Isaac-UAV-SAR-Arena12-FS120-Direct-v0, mlp cells)."""

    frame_stack = 120


@configclass
class UavSarFS8EnvCfg(UavSarEnvCfg):
    """Frame-stack 8 variant for the memoryless-optimality check (use with the mlp agent)."""

    frame_stack = 8


@configclass
class UavSarPrivPosEnvCfg(UavSarEnvCfg):
    """Ceiling variant: the normal observation plus the TRUE position (removes the localisation part of the POMDP)."""

    privileged_obs = "pos"


@configclass
class UavSarArena12PrivPosEnvCfg(UavSarArena12EnvCfg):
    """Control: the 12 m arena task plus the TRUE position in the observation, i.e. a memoryless
    policy that does not need to dead-reckon between fixes (Isaac-UAV-SAR-Arena12-PrivPos-Direct-v0, mlp cells)."""

    privileged_obs = "pos"


@configclass
class UavSarArena12EstPosEnvCfg(UavSarArena12EnvCfg):
    """Control set 3: the 12 m arena task plus the estimate of a simple onboard position estimator, the
    last (noisy) position fix plus the integral of the noisy velocity observation since that fix, delivered with the
    same delay as the observation. Uses only what every policy observes, so it is a deployable memoryless control
    (Isaac-UAV-SAR-Arena12-EstPos-Direct-v0, mlp cells). Under drifting odometry (position_fix_interval 1) the
    estimate is the odometry itself."""

    privileged_obs = "estpos"


@configclass
class UavSarPrivStateEnvCfg(UavSarEnvCfg):
    """Ceiling variant: the normal observation plus the full hidden state ("perfect memory" upper bound)."""

    privileged_obs = "state"


class UavSarEnv(DirectRLEnv):
    cfg: UavSarEnvCfg

    def __init__(self, cfg: UavSarEnvCfg, render_mode: str | None = None, **kwargs):
        self._base_obs_dim = base_obs_dim(cfg)
        cfg.observation_space = self._base_obs_dim * cfg.frame_stack + privileged_obs_dim(cfg)
        super().__init__(cfg, render_mode, **kwargs)
        n, d = self.num_envs, self.device
        c = self.cfg

        self._body_id = self._robot.find_bodies("body")[0]
        self._robot_mass = self._robot.root_physx_view.get_masses()[0].sum().item()
        self._gravity = torch.tensor(self.sim.cfg.gravity, device=d).norm().item()
        self._robot_weight = self._robot_mass * self._gravity
        inertia = self._robot.root_physx_view.get_inertias()[0, self._body_id[0]].view(-1)
        i_mean = float((inertia[0] + inertia[4] + inertia[8]) / 3.0)
        self._att_kp = i_mean * c.attitude_natural_freq**2
        self._att_kd = 2.0 * c.attitude_damping * i_mean * c.attitude_natural_freq

        # actuation buffers
        self._actions = torch.zeros(n, c.action_space, device=d)
        self._prev_actions = torch.zeros_like(self._actions)
        self._vel_cmd_w = torch.zeros(n, 3, device=d)
        self._force_w = torch.zeros(n, 1, 3, device=d)
        self._torque_w = torch.zeros(n, 1, 3, device=d)
        self._thrust_mag = torch.full((n,), self._robot_weight, device=d)
        self._z_axis = torch.tensor([0.0, 0.0, 1.0], device=d).repeat(n, 1)
        self._speed_scale = torch.tensor([c.max_speed_xy, c.max_speed_xy, c.max_speed_z], device=d)

        # task state
        self._home_w = torch.zeros(n, 3, device=d)
        self._victims_xy = torch.zeros(n, c.num_victims, 2, device=d)
        self._found = torch.zeros(n, c.num_victims, dtype=torch.bool, device=d)
        self._det_count = torch.zeros(n, c.num_victims, dtype=torch.long, device=d)
        self._last_counted = torch.full((n, c.num_victims), -10**6, dtype=torch.long, device=d)
        self._new_counted = torch.zeros(n, device=d)
        self._obstacles_xy = torch.zeros(n, c.num_obstacles, 2, device=d)
        self._wind_w = torch.zeros(n, 3, device=d)
        self._odom_bias = torch.zeros(n, 2, device=d)
        self._battery = torch.ones(n, device=d)
        self._battery_endurance = torch.full((n,), c.battery_endurance_s, device=d)
        self._energy = torch.zeros(n, device=d)
        self._dropout = torch.zeros(n, dtype=torch.bool, device=d)
        self._detection_obs = torch.zeros(n, 4, device=d)
        self._first_detection_step = torch.full((n,), -1, dtype=torch.long, device=d)
        # own step counter: episode_length_buf is randomised at the start of training
        self._ep_steps = torch.zeros(n, dtype=torch.long, device=d)
        self._next_fix = torch.zeros(n, dtype=torch.long, device=d)  # irregular fix schedule (position_fix_interval 0)
        self._false_positives = torch.zeros(n, device=d)

        cells = int(round(c.area_size / c.coverage_cell_size))
        centres = (torch.arange(cells, device=d, dtype=torch.float) + 0.5) * c.coverage_cell_size - c.area_size / 2
        gx, gy = torch.meshgrid(centres, centres, indexing="ij")
        self._cell_centres = torch.stack([gx.flatten(), gy.flatten()], dim=-1)  # [C, 2], env-local
        self._covered = torch.zeros(n, self._cell_centres.shape[0], dtype=torch.bool, device=d)

        angles = torch.arange(c.range_sensor_beams, device=d, dtype=torch.float) * (2 * math.pi / c.range_sensor_beams)
        self._beam_dirs = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)  # [B, 2], world frame
        self._tan_half_fov = math.tan(math.radians(c.sensor_half_fov_deg))

        # per-step caches filled in _update_task_state()
        self._collided = torch.zeros(n, dtype=torch.bool, device=d)
        self._out_of_bounds = torch.zeros(n, dtype=torch.bool, device=d)
        self._battery_empty = torch.zeros(n, dtype=torch.bool, device=d)
        self._all_found = torch.zeros(n, dtype=torch.bool, device=d)
        self._new_found = torch.zeros(n, device=d)
        self._new_cells = torch.zeros(n, device=d)

        self._delay = ObsHistory(n, self._base_obs_dim, c.obs_delay_steps + 1, d)
        self._stack = ObsHistory(n, self._base_obs_dim, c.frame_stack, d)
        # onboard position estimate (privileged_obs "estpos"): last fix + integrated noisy velocity, same delay as obs
        self._est_xy = torch.zeros(n, 2, device=d)
        self._est_delay = ObsHistory(n, 2, c.obs_delay_steps + 1, d)

        self._episode_sums = {
            k: torch.zeros(n, device=d)
            for k in ["victim_found", "victim_detection", "all_found", "new_cell", "collision", "out_of_bounds",
                      "action_rate"]
        }
        self.set_debug_vis(self.cfg.debug_vis)

    # ------------------------------------------------------------------
    # Scene
    # ------------------------------------------------------------------

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self._terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light_cfg.func("/World/Light", light_cfg)

    # ------------------------------------------------------------------
    # Actuation
    # ------------------------------------------------------------------

    def _pre_physics_step(self, actions: torch.Tensor):
        self._prev_actions[:] = self._actions
        self._actions[:] = actions.clamp(-1.0, 1.0)
        self._vel_cmd_w[:] = self._actions * self._speed_scale
        if self.cfg.speed_limit == "norm":
            xy = self._vel_cmd_w[:, :2]
            n = torch.linalg.norm(xy, dim=-1, keepdim=True).clamp(min=1e-6)
            self._vel_cmd_w[:, :2] = xy * torch.clamp(self.cfg.max_speed_xy / n, max=1.0)
        elif self.cfg.speed_limit != "axis":
            raise ValueError(f"speed_limit must be 'norm' or 'axis', not {self.cfg.speed_limit!r}")
        if self.cfg.altitude_limit > 0.0:
            alt = self._local_pos()[:, 2]
            vz_max = self.cfg.altitude_limit_gain * (self.cfg.altitude_limit - alt)
            self._vel_cmd_w[:, 2] = torch.minimum(self._vel_cmd_w[:, 2], vz_max)
        # wind: OU process, advanced once per policy step
        dt, tau = self.step_dt, self.cfg.wind_time_constant_s
        sigma = self.cfg.wind_std_frac_of_weight * self._robot_weight
        noise = torch.randn(self.num_envs, 2, device=self.device) * sigma * math.sqrt(2.0 * dt / tau)
        self._wind_w[:, :2] += -self._wind_w[:, :2] * (dt / tau) + noise

    def _apply_action(self):
        data = self._robot.data
        # velocity loop -> world-frame force, bounded by thrust-to-weight (vertical has priority)
        acc = self.cfg.velocity_gain * (self._vel_cmd_w - data.root_lin_vel_w)
        force = self._robot_mass * acc
        force[:, 2] += self._robot_weight
        f_max = self.cfg.thrust_to_weight * self._robot_weight
        force[:, 2] = force[:, 2].clamp(0.0, f_max)
        xy_max = torch.sqrt((f_max**2 - force[:, 2] ** 2).clamp(min=0.0))
        xy_norm = torch.linalg.norm(force[:, :2], dim=1).clamp(min=1e-6)
        force[:, :2] *= (xy_max / xy_norm).clamp(max=1.0).unsqueeze(-1)
        self._thrust_mag = torch.linalg.norm(force, dim=1)
        self._force_w[:, 0] = force + self._wind_w
        # attitude loop: keep body z up and heading at 0
        z_body = quat_apply(data.root_quat_w, self._z_axis)
        tilt_axis = torch.cross(z_body, self._z_axis, dim=-1)
        _, _, yaw = euler_xyz_from_quat(data.root_quat_w)
        torque = self._att_kp * tilt_axis - self._att_kd * data.root_ang_vel_w
        torque[:, 2] -= self._att_kp * wrap_to_pi(yaw)
        self._torque_w[:, 0] = torque
        self._robot.set_external_force_and_torque(self._force_w, self._torque_w, body_ids=self._body_id, is_global=True)

    # ------------------------------------------------------------------
    # Task state (sensing, coverage, battery, terminations) — once per policy step
    # ------------------------------------------------------------------

    def _local_pos(self) -> torch.Tensor:
        return self._robot.data.root_pos_w - self._terrain.env_origins

    def _update_task_state(self):
        c, n, d = self.cfg, self.num_envs, self.device
        self._ep_steps += 1
        pos = self._local_pos()
        xy, alt = pos[:, :2], pos[:, 2]

        # battery / energy
        if c.battery_endurance_range is None:
            drain = self.step_dt / c.battery_endurance_s * (0.5 + 0.5 * self._thrust_mag / self._robot_weight)
        else:
            drain = self.step_dt / self._battery_endurance * (0.5 + 0.5 * self._thrust_mag / self._robot_weight)
        self._battery = (self._battery - drain).clamp(min=0.0)
        self._energy += drain

        # odometry drift
        self._odom_bias += torch.randn(n, 2, device=d) * c.odom_drift_std

        # sensor dropout (Markov)
        u = torch.rand(n, device=d)
        self._dropout = torch.where(self._dropout, u > c.dropout_end_prob, u < c.dropout_start_prob)

        # detection
        r_fp = (alt.clamp(min=0.05) * self._tan_half_fov).unsqueeze(-1)  # [N,1]
        rel = self._victims_xy - xy.unsqueeze(1)  # [N,K,2]
        dist = torch.linalg.norm(rel, dim=-1)
        alt_factor = (1.0 - c.detect_altitude_decay * (alt - c.detect_altitude_ref).clamp(min=0.0)).clamp(min=0.3)
        p_det = c.detect_prob_max * (1.0 - 0.5 * dist / r_fp) * alt_factor.unsqueeze(-1)
        in_fp = dist < r_fp
        sensor_ok = ~self._dropout
        detected = in_fp & (torch.rand_like(p_det) < p_det) & sensor_ok.unsqueeze(-1)
        cooled = (self._ep_steps.unsqueeze(-1) - self._last_counted) >= c.victim_confirm_cooldown_steps
        counted = detected & ~self._found & cooled
        self._det_count += counted.long()
        self._last_counted = torch.where(counted, self._ep_steps.unsqueeze(-1), self._last_counted)
        self._new_counted = counted.float().sum(-1)
        newly = ~self._found & (self._det_count >= c.victim_confirm_detections)
        self._new_found = newly.float().sum(-1)
        self._found |= newly
        self._all_found = self._found.all(-1)
        first = (self._first_detection_step < 0) & detected.any(-1)
        self._first_detection_step[first] = self._ep_steps[first]

        # detection observation: strongest true detection, else maybe a false positive
        strength = torch.where(detected, 1.0 - dist / r_fp, torch.full_like(dist, -1.0))
        best_s, best_k = strength.max(-1)
        has_true = best_s >= 0.0
        best_rel = rel.gather(1, best_k.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
        fp = ~has_true & sensor_ok & (torch.rand(n, device=d) < c.false_positive_prob)
        fp_r = r_fp.squeeze(-1) * torch.sqrt(torch.rand(n, device=d))
        fp_a = torch.rand(n, device=d) * 2 * math.pi
        fp_rel = torch.stack([fp_r * torch.cos(fp_a), fp_r * torch.sin(fp_a)], dim=-1)
        self._false_positives += fp.float()
        rel_obs = torch.where(has_true.unsqueeze(-1), best_rel, fp_rel)
        rel_obs = rel_obs + torch.randn_like(rel_obs) * c.detection_pos_noise
        flag = (has_true | fp).float()
        s_obs = torch.where(has_true, best_s, torch.rand(n, device=d))
        self._detection_obs = torch.cat(
            [flag.unsqueeze(-1), rel_obs / c.range_sensor_max * flag.unsqueeze(-1), (s_obs * flag).unsqueeze(-1)], dim=-1
        )

        # coverage (ground truth, reward only)
        in_view = torch.linalg.norm(xy.unsqueeze(1) - self._cell_centres.unsqueeze(0), dim=-1) < r_fp
        new_cells = in_view & ~self._covered
        self._new_cells = new_cells.float().sum(-1)
        self._covered |= in_view

        # terminations
        obs_dist = torch.linalg.norm(self._obstacles_xy - xy.unsqueeze(1), dim=-1)
        self._collided = (obs_dist < c.obstacle_radius + c.drone_radius).any(-1) | (alt < c.crash_altitude)
        half = c.area_size / 2 + c.out_of_area_margin
        self._out_of_bounds = (xy.abs() > half).any(-1) | (alt > c.ceiling_altitude)
        self._battery_empty = self._battery <= 0.0

    def _range_scan(self, xy: torch.Tensor) -> torch.Tensor:
        """Distance along each beam to the nearest obstacle, normalised to [0, 1]."""
        c = self.cfg
        if c.num_obstacles == 0:
            return torch.ones(xy.shape[0], c.range_sensor_beams, device=self.device)
        rel = self._obstacles_xy - xy.unsqueeze(1)  # [N,O,2]
        t_ca = torch.einsum("nod,bd->nbo", rel, self._beam_dirs)  # [N,B,O]
        d2 = (rel**2).sum(-1).unsqueeze(1) - t_ca**2
        r2 = c.obstacle_radius**2
        hit = (d2 <= r2) & (t_ca > 0)
        t_hit = (t_ca - torch.sqrt((r2 - d2).clamp(min=0.0))).clamp(min=0.0)
        t_hit = torch.where(hit, t_hit, torch.full_like(t_hit, c.range_sensor_max))
        dist = t_hit.min(-1).values.clamp(max=c.range_sensor_max)
        dist = dist + torch.randn_like(dist) * c.range_noise_std
        return (dist / c.range_sensor_max).clamp(0.0, 1.0)

    # ------------------------------------------------------------------
    # MDP interface
    # ------------------------------------------------------------------

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # DirectRLEnv.step() calls this first after physics, so all per-step task logic lives here
        self._update_task_state()
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        died = self._collided | self._out_of_bounds | self._battery_empty | self._all_found
        return died, time_out

    def _get_rewards(self) -> torch.Tensor:
        c = self.cfg
        rewards = {
            "victim_found": self._new_found * c.rew_victim_found,
            "victim_detection": self._new_counted * c.rew_victim_detection,
            "all_found": self._all_found.float() * c.rew_all_found,
            "new_cell": self._new_cells * c.rew_new_cell,
            "collision": self._collided.float() * c.rew_collision,
            "out_of_bounds": self._out_of_bounds.float() * c.rew_out_of_bounds,
            "action_rate": torch.sum((self._actions - self._prev_actions) ** 2, dim=1) * c.rew_action_rate,
        }
        for k, v in rewards.items():
            self._episode_sums[k] += v
        return torch.sum(torch.stack(list(rewards.values())), dim=0)

    def _get_observations(self) -> dict:
        c = self.cfg
        pos = self._local_pos()
        vel = self._robot.data.root_lin_vel_w
        vel_meas = vel + torch.randn_like(vel) * c.velocity_noise_std
        vel_obs = vel_meas / self._speed_scale
        if c.position_fix_interval == 1:  # drifting odometry, no absolute fixes
            odom = pos[:, :2] + self._odom_bias + torch.randn_like(self._odom_bias) * c.odom_noise_std
            fix_flag = torch.ones(self.num_envs, 1, device=self.device)
        elif c.position_fix_interval == 0:  # irregular fixes with blackouts (same code as the indoor task)
            n, d = self.num_envs, self.device
            due = self._ep_steps >= self._next_fix
            gap = torch.empty(n, device=d).uniform_(*c.fix_gap_s)
            black = torch.rand(n, device=d) < c.fix_blackout_prob
            gap = torch.where(black, torch.empty(n, device=d).uniform_(*c.fix_blackout_s), gap)
            steps = (gap / self.step_dt).round().long().clamp(min=1)
            self._next_fix = torch.where(due, self._ep_steps + steps, self._next_fix)
            fix_flag = due.float().unsqueeze(-1)
            odom = (pos[:, :2] + torch.randn_like(pos[:, :2]) * c.position_fix_noise_std) * fix_flag
        else:
            fix_flag = (self._ep_steps % c.position_fix_interval == 0).float().unsqueeze(-1)
            odom = (pos[:, :2] + torch.randn_like(pos[:, :2]) * c.position_fix_noise_std) * fix_flag
        alt = pos[:, 2:3] + torch.randn_like(pos[:, 2:3]) * c.altimeter_noise_std
        obs = torch.cat(
            [
                vel_obs,
                odom / (c.area_size / 2),
                fix_flag,
                alt / c.altitude_max,
                self._battery.unsqueeze(-1),
                self._detection_obs,
                self._range_scan(pos[:, :2]),
                self._actions,
            ],
            dim=-1,
        )
        self._delay.push(obs)
        self._stack.push(self._delay.oldest)
        if not c.privileged_obs:
            return {"policy": self._stack.stacked}
        half = c.area_size / 2
        if c.privileged_obs == "estpos":
            if c.position_fix_interval == 1:  # drifting odometry: the odometry is the estimate
                self._est_xy = odom.clone()
            else:
                fixed = fix_flag > 0.5
                self._est_xy = torch.where(fixed, odom, self._est_xy + vel_meas[:, :2] * self.step_dt)
            self._est_delay.push(self._est_xy)
            return {"policy": torch.cat([self._stack.stacked, self._est_delay.oldest / half], dim=-1)}
        priv = [pos[:, :2] / half]
        if c.privileged_obs == "state":
            rel = (self._victims_xy - pos[:, None, :2]) * (~self._found).unsqueeze(-1)
            priv += [
                self._wind_w[:, :2] / self._robot_weight,
                rel.flatten(1) / half,
                self._found.float(),
                self._det_count.float() / c.victim_confirm_detections,
                self._dropout.float().unsqueeze(-1),
                self._covered.float(),
            ]
        return {"policy": torch.cat([self._stack.stacked, *priv], dim=-1)}

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        c, d = self.cfg, self.device
        k = len(env_ids)

        # -- episode statistics (before clearing)
        found_frac = self._found[env_ids].float().mean(-1)
        ep_len = self._ep_steps[env_ids].float()
        first = self._first_detection_step[env_ids]
        log = {f"Episode_Reward/{key}": self._episode_sums[key][env_ids].mean() for key in self._episode_sums}
        log.update({
            "Metrics/victims_found_frac": found_frac.mean().item(),
            "Metrics/victims_detected_frac": (self._det_count[env_ids] > 0).float().mean().item(),
            "Metrics/success_rate": self._all_found[env_ids].float().mean().item(),
            "Metrics/coverage_frac": self._covered[env_ids].float().mean().item(),
            "Metrics/collision_rate": self._collided[env_ids].float().mean().item(),
            "Metrics/out_of_bounds_rate": self._out_of_bounds[env_ids].float().mean().item(),
            "Metrics/battery_depleted_rate": self._battery_empty[env_ids].float().mean().item(),
            "Metrics/energy_used": self._energy[env_ids].mean().item(),
            "Metrics/false_positives_per_episode": self._false_positives[env_ids].mean().item(),
            "Metrics/episode_length_s": (ep_len * self.step_dt).mean().item(),
        })
        if (first >= 0).any():
            log["Metrics/time_to_first_detection_s"] = (first[first >= 0].float() * self.step_dt).mean().item()
        self.extras["log"] = log
        for key in self._episode_sums:
            self._episode_sums[key][env_ids] = 0.0

        self._robot.reset(env_ids)
        super()._reset_idx(env_ids)

        # -- robot at home
        origins = self._terrain.env_origins[env_ids]
        home = torch.zeros(k, 3, device=d)
        home[:, 0] = torch.empty(k, device=d).uniform_(-0.5, 0.5)
        home[:, 1] = c.home_offset_y
        home[:, 2] = c.spawn_altitude
        self._home_w[env_ids] = home
        root = self._robot.data.default_root_state[env_ids].clone()
        root[:, :3] = home + origins
        root[:, 7:] = 0.0
        self._robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        self._robot.write_joint_state_to_sim(
            self._robot.data.default_joint_pos[env_ids], self._robot.data.default_joint_vel[env_ids], None, env_ids
        )

        # -- victims and obstacles (env-local xy), away from home
        self._victims_xy[env_ids] = self._sample_points(k, c.num_victims, home[:, :2], c.victim_min_dist_from_home)
        self._obstacles_xy[env_ids] = self._sample_points(k, c.num_obstacles, home[:, :2], c.obstacle_min_dist_from_home)

        # -- hidden state
        self._found[env_ids] = False
        self._det_count[env_ids] = 0
        self._last_counted[env_ids] = -10**6
        self._covered[env_ids] = False
        self._wind_w[env_ids] = 0.0
        self._wind_w[env_ids, :2] = torch.randn(k, 2, device=d) * c.wind_std_frac_of_weight * self._robot_weight
        self._odom_bias[env_ids] = 0.0
        self._battery[env_ids] = 1.0
        if c.battery_endurance_range is not None:
            lo, hi = c.battery_endurance_range
            u = torch.rand(k, device=d)
            self._battery_endurance[env_ids] = lo * (hi / lo) ** u
        self._energy[env_ids] = 0.0
        self._dropout[env_ids] = False
        self._detection_obs[env_ids] = 0.0
        self._first_detection_step[env_ids] = -1
        self._ep_steps[env_ids] = 0
        self._next_fix[env_ids] = 0
        self._false_positives[env_ids] = 0.0
        self._actions[env_ids] = 0.0
        self._prev_actions[env_ids] = 0.0
        self._vel_cmd_w[env_ids] = 0.0
        self._delay.reset(env_ids)
        self._stack.reset(env_ids)
        self._est_xy[env_ids] = home[:, :2]
        self._est_delay.reset(env_ids)

    def _sample_points(self, k: int, m: int, home_xy: torch.Tensor, min_dist: float) -> torch.Tensor:
        half = self.cfg.area_size / 2 - 0.5
        pts = torch.empty(k, m, 2, device=self.device).uniform_(-half, half)
        for _ in range(10):
            too_close = torch.linalg.norm(pts - home_xy.unsqueeze(1), dim=-1) < min_dist
            if not too_close.any():
                break
            pts[too_close] = torch.empty(int(too_close.sum()), 2, device=self.device).uniform_(-half, half)
        return pts

    # ------------------------------------------------------------------
    # Debug visualisation
    # ------------------------------------------------------------------

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "_victim_markers"):
                self._victim_markers = VisualizationMarkers(VisualizationMarkersCfg(
                    prim_path="/Visuals/UavSar/victims",
                    markers={
                        "missing": sim_utils.SphereCfg(
                            radius=0.15, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.1, 0.1))),
                        "found": sim_utils.SphereCfg(
                            radius=0.15, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 1.0, 0.1))),
                    },
                ))
                self._obstacle_markers = VisualizationMarkers(VisualizationMarkersCfg(
                    prim_path="/Visuals/UavSar/obstacles",
                    markers={"pillar": sim_utils.CylinderCfg(
                        radius=self.cfg.obstacle_radius, height=self.cfg.ceiling_altitude, axis="Z",
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.6, 0.6)))},
                ))
            self._victim_markers.set_visibility(True)
            self._obstacle_markers.set_visibility(True)
        elif hasattr(self, "_victim_markers"):
            self._victim_markers.set_visibility(False)
            self._obstacle_markers.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not hasattr(self, "scene"):  # the viewer can call this once more while the environment closes
            return
        origins = self._terrain.env_origins
        v = torch.zeros(self.num_envs, self.cfg.num_victims, 3, device=self.device)
        v[..., :2] = self._victims_xy
        v += origins.unsqueeze(1)
        v[..., 2] = 0.15
        self._victim_markers.visualize(translations=v.view(-1, 3), marker_indices=self._found.view(-1).long())
        o = torch.zeros(self.num_envs, self.cfg.num_obstacles, 3, device=self.device)
        o[..., :2] = self._obstacles_xy
        o += origins.unsqueeze(1)
        o[..., 2] = self.cfg.ceiling_altitude / 2
        self._obstacle_markers.visualize(translations=o.view(-1, 3))
