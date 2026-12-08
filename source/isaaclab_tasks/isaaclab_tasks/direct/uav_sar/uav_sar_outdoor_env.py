# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Outdoor large-area UAV search-and-rescue.

Same POMDP and actuation abstraction as the 12 m task (UavSarEnv), with an outdoor platform and sensors:

12 m task                              | outdoor (this file)
---------------------------------------|-------------------------------------------------------------------
Crazyflie class, 2 m/s, ceiling 5 m    | Holybro X500 V2 class (PX4): 12 m/s max, climb 3 / descend 1.5 m/s, ceiling 120 m
20 Hz decisions and detections         | 2 Hz: one camera image and one lidar scan per decision (physics 50 Hz)
Pd 0.8 falling above 1 m               | Pd / false-alarm rate 0.9/0.1, 0.8/0.2, 0.7/0.3 at 30 / 60 / 100 m (8.1), linear in between
position fix every 2 s (+-0.1 m)       | SBAS GNSS every decision: slow random-walk bias + white noise (about 1 m typical)
8 thin beams, 3 m                      | Livox Mid-360 lidar (maker spec): 40 m range, vertical FOV -7..+52 deg; nearest
                                       | return per 10 deg sector (36). Plus a downward clearance sensor for descents.
4 pillars, infinitely tall             | random count per episode (1/36 .. 1/12 per m^2), random radii, heights such that
                                       | about 40 % stand above the 25 m confirmation altitude (rule: 10-15 of 30 obstacles
                                       | threaten the UAV over its up-and-down mission), 5 % reach 45-80 m; 3D collision
battery 50 s, run until empty          | one 18 min battery; the autopilot's return-to-home (PX4 low-battery failsafe) ends the
                                       | search when battery <= max(15 %, return need + 5 %): reported as "battery"
out of bounds at area/2 + 1 m          | area/2 + 15 m (stopping distance at 10 m/s + GNSS error)

Collisions are checked on the segment flown since the last decision (the drone moves up to 6 m per decision).
The return flight itself is not simulated: the episode ends when the autopilot would take over, like the 12 m task
ends when the battery is empty.
"""

from __future__ import annotations

import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from .uav_sar_env import UavSarEnv, UavSarEnvCfg

# per-axis GNSS bias std and white-noise std (m); typical horizontal error about 1.25 x bias std:
# sbas about 0.9 m (1-2 m class), spp about 3 m (2-5 m class), rtk about 2 cm (1-3 cm class)
GNSS_MODES = {"sbas": (0.7, 0.1), "spp": (2.5, 0.3), "rtk": (0.015, 0.005)}


@configclass
class UavSarOutdoorEnvCfg(UavSarEnvCfg):
    episode_length_s = 1100.0  # > 18 min battery; the return-to-home trigger ends episodes first
    decimation = 25  # 50 Hz physics, 2 Hz policy (same velocity/attitude response as 100 Hz, checked; 1.7x faster)
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 50,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply",
            static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
        ),
    )
    debug_vis = False
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=128, env_spacing=760.0, replicate_physics=True)

    # search area; home sits home_inset inside the middle of the bottom edge. Derived sizes (env spacing, home,
    # coverage cells, obstacle buffer) are computed from area_size in UavSarOutdoorEnv.__init__.
    area_size = 700.0
    out_of_area_margin = 15.0
    home_inset = 5.0
    coverage_cells_per_side = 48
    ceiling_altitude = 120.0
    altitude_max = 120.0  # observation normaliser

    # victims (count never observed; uniform placement, never density-based)
    num_victims = 3
    victim_min_dist_from_home = 20.0
    victim_confirm_detections = 3
    victim_confirm_cooldown_steps = 2  # 1 s at 2 Hz

    # downward camera: altitude-dependent detection (8.1 levels mapped to these altitudes, linear in between)
    sensor_half_fov_deg = 35.0
    detect_level_alt = (30.0, 60.0, 100.0)
    detect_level_pd = (0.9, 0.8, 0.7)
    detect_level_pfa = (0.1, 0.2, 0.3)
    detection_pos_noise = 0.3  # m, relative geolocation of a detection from one image
    detection_rel_scale = 84.0  # normaliser of the detection offset (footprint radius at the 120 m ceiling)
    dropout_start_prob = 0.05  # per image; same 9 % dropout share as the 12 m task, about 1 s long
    dropout_end_prob = 0.5

    # GNSS: "sbas" (main, about 1 m), "spp" (standalone, 2-5 m) or "rtk" (1-3 cm); Jiang et al. 2026, Table 4.
    # Error = bias (first-order Gauss-Markov per axis) + white noise (Pegasus GPS model structure, paper 4.4).
    # gnss_bias_std / gnss_noise_std < 0: take the value of gnss_mode from GNSS_MODES
    gnss_mode = "sbas"
    gnss_bias_std = -1.0
    gnss_noise_std = -1.0
    gnss_bias_tau_s = 60.0
    altimeter_noise_std = 0.1

    # obstacles: vertical cylinders, random count, heights and radii per episode
    obstacle_density = (1.0 / 36.0, 1.0 / 12.0)  # pillars per m^2 (12 m task: 4 and 12 pillars in 144 m^2)
    # (share, min, max) m. Low (houses, small trees, rubble) / medium (tall trees, multi-storey buildings) / tall
    # (towers, high-rise): 40 % reach above 25 m, i.e. about 12 of 30 obstacles threaten a UAV that descends to
    # confirm (rule 10-15 of 30); 4-5 % stand above a 50 m search altitude. [design choice]
    obstacle_height_bins = ((0.60, 2.0, 25.0), (0.35, 25.0, 45.0), (0.05, 45.0, 80.0))
    obstacle_radius = 0.3
    large_obstacle_frac = 0.1
    large_obstacle_radius = (0.5, 1.2)
    obstacle_min_dist_from_home = 10.0
    drone_radius = 0.35  # X500 V2 class: 500 mm wheelbase plus propellers

    # Livox Mid-360 (maker spec, livoxtech.com/mid-360/specs): 40 m @ 10 % reflectivity (70 m @ 80 %),
    # FOV 360 x (-7..+52) deg, range precision 2 cm, 10 Hz. Mounted upright (as in 12.6, which uses the sensor's own
    # FOV). Reported per 10 deg sector: horizontal distance to the nearest obstacle surface the FOV sees, i.e. whose
    # top is above the lower FOV edge (alt - distance x tan 7 deg).
    range_sensor_beams = 36
    range_sensor_max = 40.0
    range_noise_std = 0.02
    lidar_fov_down_deg = 7.0
    # downward clearance sensor (rangefinder covering the drone's footprint): vertical gap to the ground or to the top
    # of any obstacle the drone would hit when descending straight down; capped at down_range_max. One extra input.
    down_range_max = 40.0
    extra_obs_dim = 1

    # battery: one 18 min battery; PX4 defaults BAT_LOW_THR 0.15, BAT_EMERGEN_THR 0.05
    battery_endurance_s = 1080.0
    battery_low = 0.15
    battery_emergency = 0.05
    rtl_speed_xy = 10.0
    obs_delay_steps = 0  # sensing latency (tens of ms) is far below one 0.5 s decision

    # actuation (PX4 defaults: MPC_XY_VEL_MAX 12, MPC_Z_VEL_MAX_UP 3, MPC_Z_VEL_MAX_DN 1.5 m/s)
    max_speed_xy = 12.0
    max_speed_z = 3.0
    max_speed_down = 1.5

    # rewards: same terms as the 12 m task; full coverage is worth the same total as there (144 cells x 0.2)
    rew_coverage_total = 28.8


@configclass
class UavSarOutdoor300EnvCfg(UavSarOutdoorEnvCfg):
    area_size = 300.0
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=256, env_spacing=360.0, replicate_physics=True)


@configclass
class UavSarOutdoor500EnvCfg(UavSarOutdoorEnvCfg):
    area_size = 500.0
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=128, env_spacing=560.0, replicate_physics=True)


@configclass
class UavSarOutdoor700EnvCfg(UavSarOutdoorEnvCfg):
    area_size = 700.0


class UavSarOutdoorEnv(UavSarEnv):
    cfg: UavSarOutdoorEnvCfg

    def __init__(self, cfg: UavSarOutdoorEnvCfg, render_mode: str | None = None, **kwargs):
        assert not cfg.privileged_obs and cfg.frame_stack == 1, "outdoor task: use gnss_mode='rtk' as the ceiling"
        a = cfg.area_size
        cfg.scene.env_spacing = max(cfg.scene.env_spacing, a + 2 * cfg.out_of_area_margin + 30.0)
        cfg.home_offset_y = -(a / 2 - cfg.home_inset)
        cfg.coverage_cell_size = a / cfg.coverage_cells_per_side
        cfg.rew_new_cell = cfg.rew_coverage_total / cfg.coverage_cells_per_side**2
        cfg.num_obstacles = int(math.ceil(a * a * cfg.obstacle_density[1]))  # buffer size; active count per episode
        super().__init__(cfg, render_mode, **kwargs)
        n, d, c = self.num_envs, self.device, self.cfg
        self._speed_scale = torch.tensor([c.max_speed_xy, c.max_speed_xy, c.max_speed_z], device=d)
        # sector k is centred on k x 10 deg (the base class builds the same directions for its beams)
        self._sector = 2 * math.pi / c.range_sensor_beams
        self._obs_h = torch.zeros(n, c.num_obstacles, device=d)
        self._obs_r = torch.full((n, c.num_obstacles), c.obstacle_radius, device=d)
        self._obs_on = torch.zeros(n, c.num_obstacles, dtype=torch.bool, device=d)
        self._num_obs = torch.zeros(n, dtype=torch.long, device=d)
        self._gnss_bias = torch.zeros(n, 2, device=d)
        self._prev_pos = torch.zeros(n, 3, device=d)
        self._tan_fov_down = math.tan(math.radians(c.lidar_fov_down_deg))
        self._lv_alt = torch.tensor(c.detect_level_alt, device=d)
        self._lv_pd = torch.tensor(c.detect_level_pd, device=d)
        self._lv_pfa = torch.tensor(c.detect_level_pfa, device=d)
        bias, noise = GNSS_MODES[c.gnss_mode]
        self._gnss_sb = c.gnss_bias_std if c.gnss_bias_std >= 0 else bias
        self._gnss_sn = c.gnss_noise_std if c.gnss_noise_std >= 0 else noise

    # ------------------------------------------------------------------
    # Actuation: asymmetric vertical speed limits
    # ------------------------------------------------------------------

    def _pre_physics_step(self, actions: torch.Tensor):
        super()._pre_physics_step(actions)
        down = self._actions[:, 2] < 0
        self._vel_cmd_w[down, 2] = self._actions[down, 2] * self.cfg.max_speed_down

    # ------------------------------------------------------------------
    # Sensing and task state, once per decision (2 Hz)
    # ------------------------------------------------------------------

    def _level(self, alt: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        """Piecewise-linear in altitude through the detection levels, constant outside them."""
        x = self._lv_alt
        a = alt.clamp(float(x[0]), float(x[-1]))
        i = torch.searchsorted(x, a.contiguous(), right=True).clamp(1, len(x) - 1)
        x0, x1, y0, y1 = x[i - 1], x[i], values[i - 1], values[i]
        return y0 + (y1 - y0) * (a - x0) / (x1 - x0)

    def _update_task_state(self):
        c, n, d = self.cfg, self.num_envs, self.device
        self._ep_steps += 1
        pos = self._local_pos()
        xy, alt = pos[:, :2], pos[:, 2]

        # battery / energy (drain scales with thrust, as in the 12 m task)
        drain = self.step_dt / c.battery_endurance_s * (0.5 + 0.5 * self._thrust_mag / self._robot_weight)
        self._battery = (self._battery - drain).clamp(min=0.0)
        self._energy += drain

        # GNSS bias: first-order Gauss-Markov per axis
        phi = math.exp(-self.step_dt / c.gnss_bias_tau_s)
        self._gnss_bias = phi * self._gnss_bias + self._gnss_sb * math.sqrt(1 - phi * phi) * torch.randn(n, 2, device=d)

        # camera dropout (Markov, not flagged)
        u = torch.rand(n, device=d)
        self._dropout = torch.where(self._dropout, u > c.dropout_end_prob, u < c.dropout_start_prob)

        # detection: one image per decision; Pd and false-alarm rate depend on altitude, uniform inside the footprint
        r_fp = (alt.clamp(min=0.05) * self._tan_half_fov).unsqueeze(-1)
        rel = self._victims_xy - xy.unsqueeze(1)
        dist = torch.linalg.norm(rel, dim=-1)
        pd = self._level(alt, self._lv_pd).unsqueeze(-1)
        pfa = self._level(alt, self._lv_pfa)
        sensor_ok = ~self._dropout
        detected = (dist < r_fp) & (torch.rand_like(dist) < pd) & sensor_ok.unsqueeze(-1)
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

        strength = torch.where(detected, 1.0 - dist / r_fp, torch.full_like(dist, -1.0))
        best_s, best_k = strength.max(-1)
        has_true = best_s >= 0.0
        best_rel = rel.gather(1, best_k.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
        fp = ~has_true & sensor_ok & (torch.rand(n, device=d) < pfa)
        fp_r = r_fp.squeeze(-1) * torch.sqrt(torch.rand(n, device=d))
        fp_a = torch.rand(n, device=d) * 2 * math.pi
        fp_rel = torch.stack([fp_r * torch.cos(fp_a), fp_r * torch.sin(fp_a)], dim=-1)
        self._false_positives += fp.float()
        rel_obs = torch.where(has_true.unsqueeze(-1), best_rel, fp_rel)
        rel_obs = rel_obs + torch.randn_like(rel_obs) * c.detection_pos_noise
        flag = (has_true | fp).float()
        s_obs = torch.where(has_true, best_s, torch.rand(n, device=d))
        self._detection_obs = torch.cat(
            [flag.unsqueeze(-1), rel_obs / c.detection_rel_scale * flag.unsqueeze(-1), (s_obs * flag).unsqueeze(-1)],
            dim=-1,
        )

        # coverage (ground truth, reward only)
        in_view = torch.linalg.norm(xy.unsqueeze(1) - self._cell_centres.unsqueeze(0), dim=-1) < r_fp
        self._new_cells = (in_view & ~self._covered).float().sum(-1)
        self._covered |= in_view

        # collision: closest approach of the segment flown since the last decision, below the obstacle top
        p0 = self._prev_pos[:, :2]
        seg = xy - p0
        seg_len2 = (seg**2).sum(-1, keepdim=True).clamp(min=1e-9)
        rel0 = self._obstacles_xy - p0.unsqueeze(1)
        t = ((rel0 * seg.unsqueeze(1)).sum(-1) / seg_len2).clamp(0.0, 1.0)
        closest = p0.unsqueeze(1) + t.unsqueeze(-1) * seg.unsqueeze(1)
        gap = torch.linalg.norm(self._obstacles_xy - closest, dim=-1) - self._obs_r - c.drone_radius
        low = torch.minimum(self._prev_pos[:, 2], alt).unsqueeze(-1) < self._obs_h
        hit = self._obs_on & low & (gap < 0)
        self._collided = hit.any(-1) | (alt < c.crash_altitude)
        self._hit_obstacle = torch.where(hit.any(-1), hit.float().argmax(-1), -1)  # for diagnostics
        self._prev_pos = pos.clone()

        half = c.area_size / 2 + c.out_of_area_margin
        self._out_of_bounds = (xy.abs() > half).any(-1) | (alt > c.ceiling_altitude)

        # autopilot return-to-home trigger: keep enough battery to fly home and land with 5 % left, and never
        # search below the 15 % low level. Reported as "battery" (the search ended before all victims were found).
        t_home = torch.linalg.norm(xy - self._home_w[:, :2], dim=-1) / c.rtl_speed_xy + alt / c.max_speed_down
        need = t_home / c.battery_endurance_s + c.battery_emergency
        self._battery_empty = self._battery <= torch.clamp(need, min=c.battery_low)

    def _range_scan(self, xy: torch.Tensor) -> torch.Tensor:
        """Nearest lidar return per 10 deg sector (obstacles the -7..+52 deg FOV sees), normalised to [0, 1]."""
        c, n, B = self.cfg, self.num_envs, self.cfg.range_sensor_beams
        alt = self._local_pos()[:, 2]
        rel = self._obstacles_xy - xy.unsqueeze(1)
        dist = torch.linalg.norm(rel, dim=-1)
        surf = (dist - self._obs_r).clamp(min=0.0)
        seen = self._obs_on & (surf < c.range_sensor_max) & (
            self._obs_h >= alt.unsqueeze(-1) - surf * self._tan_fov_down)
        out = torch.full((n * B,), c.range_sensor_max, device=self.device)
        e, o = torch.nonzero(seen, as_tuple=True)
        if len(e):
            dd, rr = dist[e, o], self._obs_r[e, o]
            rng = (dd - rr).clamp(min=0.0)
            theta = torch.atan2(rel[e, o, 1], rel[e, o, 0]) % (2 * math.pi)
            half_w = torch.asin((rr / dd.clamp(min=1e-6)).clamp(max=1.0))  # angular half-width of the cylinder
            sc = torch.floor(theta / self._sector + 0.5)  # sector holding the centre (unwrapped)
            for j in range(-10, 11):  # half_w <= 90 deg spans at most 10 sectors either side
                k = sc + j
                hit = ((k + 0.5) * self._sector > theta - half_w) & ((k - 0.5) * self._sector < theta + half_w)
                if j == 0:
                    r_k = rng  # the sector holding the centre bearing sees the closest surface point
                else:  # other sectors: first hit along their edge ray nearest to the centre bearing
                    dphi = (abs(j) - 0.5) * self._sector - torch.sign(torch.tensor(float(j))) * (theta - sc * self._sector)
                    dphi = dphi.clamp(min=0.0)
                    r_k = dd * torch.cos(dphi) - torch.sqrt((rr**2 - (dd * torch.sin(dphi)) ** 2).clamp(min=0.0))
                    r_k = torch.maximum(r_k, rng)
                idx = e[hit] * B + (k[hit].long() % B)
                out.scatter_reduce_(0, idx, r_k[hit], reduce="amin")
        out = out.view(n, B)
        out = out + torch.randn_like(out) * c.range_noise_std
        return (out / c.range_sensor_max).clamp(0.0, 1.0)

    # ------------------------------------------------------------------
    # MDP interface
    # ------------------------------------------------------------------

    def _get_observations(self) -> dict:
        c = self.cfg
        pos = self._local_pos()
        vel = self._robot.data.root_lin_vel_w
        vel_obs = (vel + torch.randn_like(vel) * c.velocity_noise_std) / self._speed_scale
        gnss = pos[:, :2] + self._gnss_bias + torch.randn_like(self._gnss_bias) * self._gnss_sn
        fix_flag = torch.ones(self.num_envs, 1, device=self.device)  # a GNSS fix (5-20 Hz) every decision
        alt = pos[:, 2:3] + torch.randn_like(pos[:, 2:3]) * c.altimeter_noise_std
        obs = torch.cat(
            [
                vel_obs,
                gnss / (c.area_size / 2),
                fix_flag,
                alt / c.altitude_max,
                self._battery.unsqueeze(-1),
                self._detection_obs,
                self._range_scan(pos[:, :2]),
                self._actions,
                self._down_clearance(pos).unsqueeze(-1) / c.down_range_max,
            ],
            dim=-1,
        )
        self._delay.push(obs)
        self._stack.push(self._delay.oldest)
        return {"policy": self._stack.stacked}

    def _down_clearance(self, pos: torch.Tensor) -> torch.Tensor:
        """Vertical gap below the drone to the ground or the highest obstacle under its footprint (+ noise), capped."""
        c = self.cfg
        under = self._obs_on & (
            torch.linalg.norm(self._obstacles_xy - pos[:, None, :2], dim=-1) < self._obs_r + c.drone_radius)
        top = torch.where(under, self._obs_h, torch.zeros_like(self._obs_h)).max(-1).values
        gap = pos[:, 2] - top + torch.randn_like(top) * c.range_noise_std
        return gap.clamp(0.0, c.down_range_max)

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        super()._reset_idx(env_ids)  # robot at home, victims, obstacle positions, hidden state
        c, d, k, O = self.cfg, self.device, len(env_ids), self.cfg.num_obstacles
        area = c.area_size * c.area_size
        dens = torch.empty(k, device=d).uniform_(*c.obstacle_density)
        self._num_obs[env_ids] = (dens * area).round().long().clamp(max=O)
        self._obs_on[env_ids] = torch.arange(O, device=d).unsqueeze(0) < self._num_obs[env_ids].unsqueeze(-1)
        # heights: pick a bin by share, then uniform inside it
        cum = torch.tensor([b[0] for b in c.obstacle_height_bins], device=d).cumsum(0)
        lo = torch.tensor([b[1] for b in c.obstacle_height_bins], device=d)
        hi = torch.tensor([b[2] for b in c.obstacle_height_bins], device=d)
        b = torch.bucketize(torch.rand(k, O, device=d) * cum[-1], cum, right=True).clamp(max=len(cum) - 1)
        self._obs_h[env_ids] = lo[b] + (hi[b] - lo[b]) * torch.rand(k, O, device=d)
        large = torch.rand(k, O, device=d) < c.large_obstacle_frac
        r_large = torch.empty(k, O, device=d).uniform_(*c.large_obstacle_radius)
        self._obs_r[env_ids] = torch.where(large, r_large, torch.full_like(r_large, c.obstacle_radius))
        self._gnss_bias[env_ids] = torch.randn(k, 2, device=d) * self._gnss_sb
        self._prev_pos[env_ids] = self._home_w[env_ids]

    def _sample_points(self, k: int, m: int, home_xy: torch.Tensor, min_dist: float) -> torch.Tensor:
        # same as the base class, but with a margin that scales with the arena and a loop bounded for 10^4 points
        half = self.cfg.area_size / 2 - 1.0
        pts = torch.empty(k, m, 2, device=self.device).uniform_(-half, half)
        for _ in range(20):
            too_close = torch.linalg.norm(pts - home_xy.unsqueeze(1), dim=-1) < min_dist
            if not too_close.any():
                break
            pts[too_close] = torch.empty(int(too_close.sum()), 2, device=self.device).uniform_(-half, half)
        return pts
