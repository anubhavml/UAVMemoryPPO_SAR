# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""UAV search-and-rescue in a damaged indoor building, 15 x 15 m (Paper 1 task v2).

Subclass of the 12 m task
(uav_sar_env.py), which stays unchanged. Changes:
  - building: 15 x 15 m, 3 m ceiling, solid outer walls, 2-3 rooms with 1-2 doorways, random debris (pillars,
    furniture boxes, broken wall pieces, tables); a new random layout every episode (indoor_layout.py)
  - collision: walls, partitions, debris, table tops, ceiling and floor (out of bounds can no longer happen)
  - range sensing: 8 horizontal directions (every 45 deg) and up, 4 m (yaw is held at 0, so body = world axes); the
    stock Multi-ranger's 4 horizontal directions left 90 deg blind gaps that pillars and door edges fell into
    (in a pilot, 15-22 % of missions crashed into pillars); 8 directions as in the 12 m task;
    height = distance to the surface below (Flow deck: floor, box or table top)
  - camera: downward cone as before, plus line of sight; victims are two body points (head, feet), some partly under
    a table; a victim is detectable when a point is inside the cone and not hidden by a wall, pillar, box or table top
  - position fixes at irregular gaps (mean 2 s, occasional blackouts); drafts 5 % of weight; 120 s battery with
    return-to-home before it runs out (reserve + return through the doorways), so about 96-102 s of search; 4 victims
Observation: 24 values (velocity 3, fix 2, fix flag 1, height 1, time left 1, detection 4, range 9, last action 3).
Reward: as the 12 m task, plus rew_new_room the first time the drone enters each room other than the start room, and a
small proximity penalty within proximity_dist of an obstacle (horizontal beams).
Autopilot collision prevention (PX4 style) limits the commanded speed toward obstacles the range beams see.
The camera model is a [design choice]: the stock Crazyflie AI-deck camera faces forward; here it faces down.
"""

from __future__ import annotations

import math

import torch

import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from . import indoor_layout as L
from .uav_sar_env import UavSarEnv, UavSarEnvCfg


@configclass
class UavSarIndoorEnvCfg(UavSarEnvCfg):
    episode_length_s = 145.0  # never binds: return-to-home ends the search after about 96-102 s
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=20.0, replicate_physics=True)

    # building
    area_size = 15.0
    ceiling_altitude = 3.0
    altitude_max = 3.0  # observation normaliser
    spawn_altitude = 1.5
    home_offset_y = -6.0  # canonical frame; the layout is then turned by a random multiple of 90 deg
    home_inset = 1.5
    rotate_layout = True
    wall_thickness = 0.15
    rooms_prob_three = 0.5  # else 2 rooms
    min_room_width = 4.0
    door_width = (1.2, 1.5)
    door_corner_margin = 0.5
    door_clear = 1.0  # no debris within this distance of a doorway (both sides)
    home_clear = 1.0
    object_gap = 0.5  # free space between debris and any wall or other debris
    layout_candidates = 24
    # layouts come from a pool generated in one batch (one generate() call costs ~30 ms of kernel launches whatever
    # its size). The pool is regenerated on every full reset (so evaluation after torch.manual_seed(seed) + reset()
    # gives identical layouts) and every layout_pool_refresh_steps policy steps (so training keeps seeing new ones).
    layout_pool_size = 16384
    layout_pool_refresh_steps = 100

    # debris (counts drawn per episode, inclusive; scaled by debris_scale in the test conditions)
    debris_scale = 1.0
    num_pillars = (0, 3)
    pillar_radius = 0.3
    num_boxes = (2, 6)
    box_size = (0.5, 1.5)
    box_height = (0.5, 1.2)
    num_wall_pieces = (0, 3)
    wall_piece_length = (1.0, 2.5)
    wall_piece_height = (1.0, 3.0)
    num_tables = (1, 3)
    table_size = (0.8, 1.5)
    table_height = (0.7, 0.8)  # top surface
    table_thickness = 0.05
    num_obstacles = 0  # the base class's cylinders are not used

    # victims
    num_victims = 4
    victim_length = 0.5  # head-to-feet, the two detectable points
    victim_z = 0.1
    victim_clear = 0.15
    victim_min_sep = 1.0
    victim_under_table_prob = 0.3
    victim_under_depth = (0.1, 0.35)  # how far the hidden point lies under the table edge

    # sensing
    range_sensor_beams = 9  # 8 horizontal directions (0, 45, ..., 315 deg) + up
    range_sensor_max = 4.0
    range_noise_std = 0.02
    camera_offset_z = -0.02  # camera just below the body centre

    # localisation: absolute fix after a random gap (position_fix_interval = 1 keeps the drifting-odometry mode)
    position_fix_interval = 0
    fix_gap_s = (1.0, 3.0)
    fix_blackout_prob = 0.1
    fix_blackout_s = (4.0, 6.0)

    # disturbances and mission time limit
    wind_std_frac_of_weight = 0.05
    battery_endurance_s = 120.0  # 2 min at hover; with the return reserve about 96-102 s of search
    # return-to-home: the search ends (and the autopilot flies home) as soon as the remaining battery falls to what the
    # return needs plus an emergency reserve, and never below the low level; the battery therefore never runs out
    # during the mission. Return path: through the doorways (door 2, door 1) to home, x detour factor, at rtl_speed_xy,
    # then the descent. Reported as "battery" (search ended before all victims were found). Same rule as the outdoor task.
    rtl_speed_xy = 1.5  # m/s, assumed autopilot return speed indoors [design choice] (below the 2 m/s limit)
    rtl_detour_factor = 1.2  # debris detours on the way back [design choice]
    battery_low = 0.15  # never search below 15 %
    battery_emergency = 0.05  # 5 % left on landing

    # reward: the 12 m task's terms plus a one-off bonus for entering each room other than the start room (ground truth,
    # like the coverage reward; in a pilot, policies searched the start room and rarely went through a door)
    rew_new_room = 1.0
    # proximity penalty (pilot 2: 22-28 % crashes): per step, scaled linearly from 0 at proximity_dist to the full value
    # at contact, on the nearest horizontal range reading (ground truth; ceiling and floor are left to the autopilot)
    rew_proximity = -0.1
    proximity_dist = 0.5

    # autopilot collision prevention (PX4 "Collision Prevention" style): the velocity command toward each range beam
    # (8 horizontal, up) and toward the surface below is limited so the drone can stop before it:
    # v_max = (measured distance - margin) / cp_time. Obstacles between beams are not seen (as on the real sensor).
    collision_prevention = True
    cp_margin = 0.25  # m from the drone centre (drone radius 0.1 m)
    cp_margin_down = 0.4  # m above the surface below (crash height 0.3 m above the floor)
    cp_time = 0.4  # s: velocity loop (1/4 s) + one decision step + slack


@configclass
class UavSarIndoorFS8EnvCfg(UavSarIndoorEnvCfg):
    frame_stack = 8


@configclass
class UavSarIndoorPrivPosEnvCfg(UavSarIndoorEnvCfg):
    privileged_obs = "pos"


@configclass
class UavSarIndoorPrivStateEnvCfg(UavSarIndoorEnvCfg):
    privileged_obs = "state"


class UavSarIndoorEnv(UavSarEnv):
    cfg: UavSarIndoorEnvCfg

    def __init__(self, cfg: UavSarIndoorEnvCfg, render_mode: str | None = None, **kwargs):
        cfg.num_obstacles = 0
        super().__init__(cfg, render_mode, **kwargs)
        n, d, c = self.num_envs, self.device, self.cfg
        nb, npl = L.buffer_sizes(c)
        V = c.num_victims
        self._boxes = torch.zeros(n, nb, 6, device=d)
        self._box_on = torch.zeros(n, nb, dtype=torch.bool, device=d)
        self._box_kind = torch.zeros(n, nb, dtype=torch.long, device=d)
        self._pillars = torch.zeros(n, npl, 2, device=d)
        self._pillar_on = torch.zeros(n, npl, dtype=torch.bool, device=d)
        self._victim_pts = torch.zeros(n, V, 2, 3, device=d)
        self._under_table = torch.zeros(n, V, dtype=torch.bool, device=d)
        self._victim_room = torch.zeros(n, V, dtype=torch.long, device=d)
        self._doors = torch.zeros(n, 2, 4, device=d)
        self._door_on = torch.zeros(n, 2, dtype=torch.bool, device=d)
        self._layout_kind = torch.zeros(n, dtype=torch.long, device=d)
        self._canon = torch.zeros(n, 4, device=d)  # y1, y2, x2, rot (for room_of)
        self._rooms_visited = torch.zeros(n, 3, dtype=torch.bool, device=d)
        self._next_fix = torch.zeros(n, dtype=torch.long, device=d)
        self._down_gap = torch.zeros(n, device=d)
        self._return_s = torch.zeros(n, device=d)
        # range rays: 8 horizontal (world frame; heading held at 0), up, and the downward height sensor
        self._n_horiz = c.range_sensor_beams - 1
        ang = torch.arange(self._n_horiz, device=d, dtype=torch.float) * (2 * math.pi / self._n_horiz)
        horiz = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1)
        self._ray_dirs = torch.cat([horiz, torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], device=d)], 0)
        self._new_room = torch.zeros(n, device=d)
        self._near = torch.zeros(n, device=d)
        self._episode_sums["new_room"] = torch.zeros(n, device=d)
        self._episode_sums["proximity"] = torch.zeros(n, device=d)
        self._layout_log: dict = {}
        self._pool: L.Layout | None = None
        self._pool_age = 0

    # ------------------------------------------------------------------
    # Layout helpers
    # ------------------------------------------------------------------

    def _layout_view(self, env_ids: torch.Tensor | slice = slice(None)) -> L.Layout:
        """Minimal Layout view for room_of() on stored envs."""
        cn = self._canon[env_ids]
        return L.Layout(self._boxes[env_ids], self._box_on[env_ids], self._box_kind[env_ids], self._pillars[env_ids],
                        self._pillar_on[env_ids], self._home_w[env_ids, :2], self._victim_pts[env_ids],
                        self._under_table[env_ids], self._doors[env_ids], self._door_on[env_ids],
                        self._layout_kind[env_ids], cn[:, 0], cn[:, 1], cn[:, 2], cn[:, 3].long(),
                        torch.zeros(cn.shape[0], dtype=torch.long, device=self.device))

    def _rays(self, pos: torch.Tensor) -> torch.Tensor:
        """Distances [N, H + 2] along the H horizontal directions, up, down to walls / debris / pillars / ceiling /
        floor (uncapped below 100 m)."""
        c, h = self.cfg, self._n_horiz
        n, r = pos.shape[0], self._ray_dirs.shape[0]
        o = pos.unsqueeze(1).expand(n, r, 3)
        big = 100.0
        dist = L.ray_boxes(o, self._ray_dirs.unsqueeze(0).expand(n, r, 3), self._boxes, self._box_on, big)
        dist[:, :h] = torch.minimum(dist[:, :h], L.ray_pillars(pos[:, :2], self._ray_dirs[:h, :2], self._pillars,
                                                               self._pillar_on, c.pillar_radius, big))
        dist[:, h] = torch.minimum(dist[:, h], c.ceiling_altitude - pos[:, 2])
        dist[:, h + 1] = torch.minimum(dist[:, h + 1], pos[:, 2])
        return dist.clamp(min=0.0)

    # ------------------------------------------------------------------
    # Task state
    # ------------------------------------------------------------------

    def _update_task_state(self):
        c, n, d = self.cfg, self.num_envs, self.device
        self._ep_steps += 1
        self._pool_age += 1
        pos = self._local_pos()
        xy, alt = pos[:, :2], pos[:, 2]

        drain = self.step_dt / c.battery_endurance_s * (0.5 + 0.5 * self._thrust_mag / self._robot_weight)
        self._battery = (self._battery - drain).clamp(min=0.0)
        self._energy += drain
        self._odom_bias += torch.randn(n, 2, device=d) * c.odom_drift_std
        u = torch.rand(n, device=d)
        self._dropout = torch.where(self._dropout, u > c.dropout_end_prob, u < c.dropout_start_prob)

        # detection: per body point, inside the downward cone and in line of sight; one draw per victim
        V = c.num_victims
        cam = pos + torch.tensor([0.0, 0.0, c.camera_offset_z], device=d)
        pts = self._victim_pts.view(n, 2 * V, 3)
        r_fp = (alt.clamp(min=0.05) * self._tan_half_fov).unsqueeze(-1)  # [N, 1]
        rel_p = pts[..., :2] - xy.unsqueeze(1)
        dist_p = torch.linalg.norm(rel_p, dim=-1)  # [N, 2V]
        visible = (dist_p < r_fp) & ~L.segments_blocked(cam, pts, self._boxes, self._box_on, self._pillars,
                                                         self._pillar_on, c.pillar_radius)
        dist_v = torch.where(visible, dist_p, torch.full_like(dist_p, 1e6)).view(n, V, 2)
        dist, which = dist_v.min(-1)  # closest visible point per victim
        in_fp = dist < 1e5
        rel = rel_p.view(n, V, 2, 2).gather(2, which.view(n, V, 1, 1).expand(-1, -1, 1, 2)).squeeze(2)
        alt_factor = (1.0 - c.detect_altitude_decay * (alt - c.detect_altitude_ref).clamp(min=0.0)).clamp(min=0.3)
        p_det = c.detect_prob_max * (1.0 - 0.5 * dist.clamp(max=1e3) / r_fp).clamp(min=0.0) * alt_factor.unsqueeze(-1)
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

        # coverage (reward only): floor cells inside the footprint and in line of sight (nearest cells only)
        cd = torch.linalg.norm(xy.unsqueeze(1) - self._cell_centres.unsqueeze(0), dim=-1)  # [N, C]
        kk = min(24, cd.shape[1])
        near_d, near_i = torch.topk(cd, kk, dim=-1, largest=False)
        cells = torch.cat([self._cell_centres[near_i], torch.full((n, kk, 1), 0.02, device=d)], -1)
        seen = (near_d < r_fp) & ~L.segments_blocked(cam, cells, self._boxes, self._box_on, self._pillars,
                                                      self._pillar_on, c.pillar_radius)
        in_view = torch.zeros_like(self._covered)
        in_view.scatter_(1, near_i, seen)
        self._new_cells = (in_view & ~self._covered).float().sum(-1)
        self._covered |= in_view

        # rooms reached (diagnostics)
        room = L.room_of(xy.unsqueeze(1), self._layout_view()).squeeze(1)
        self._new_room = (~self._rooms_visited.gather(1, room.unsqueeze(-1)).squeeze(-1)).float()
        self._near = self._rays(pos)[:, :self._n_horiz].min(-1).values  # nearest obstacle on a horizontal beam
        self._rooms_visited.scatter_(1, room.unsqueeze(-1), True)
        self._return_s = self._return_time(xy, alt, room)

        # terminations: any contact with the building, debris, floor or ceiling
        hit = L.sphere_hits(pos, c.drone_radius, self._boxes, self._box_on, self._pillars, self._pillar_on,
                            c.pillar_radius)
        self._collided = hit | (alt < c.crash_altitude) | (alt > c.ceiling_altitude - c.drone_radius)
        half = c.area_size / 2 + c.out_of_area_margin
        self._out_of_bounds = (xy.abs() > half).any(-1)
        # return-to-home trigger (the battery never runs out: see cfg)
        need = self._return_s / c.battery_endurance_s + c.battery_emergency
        self._battery_empty = self._battery <= torch.clamp(need, min=c.battery_low)

    def _return_time(self, xy: torch.Tensor, alt: torch.Tensor, room: torch.Tensor) -> torch.Tensor:
        """Seconds the autopilot needs to fly home through the doorways (room 2 -> door 2 -> door 1 -> home) and land."""
        c = self.cfg
        home = self._home_w[:, :2]
        d1 = (self._doors[:, 0, :2] + self._doors[:, 0, 2:]) / 2
        d2 = (self._doors[:, 1, :2] + self._doors[:, 1, 2:]) / 2
        nrm = lambda a, b: torch.linalg.norm(a - b, dim=-1)  # noqa: E731
        path = torch.where(room == 0, nrm(xy, home), nrm(xy, d1) + nrm(d1, home))
        path = torch.where(room == 2, nrm(xy, d2) + nrm(d2, d1) + nrm(d1, home), path)
        return path * c.rtl_detour_factor / c.rtl_speed_xy + alt / c.max_speed_z

    def _get_rewards(self) -> torch.Tensor:
        c = self.cfg
        r_room = self._new_room * c.rew_new_room
        r_prox = ((c.proximity_dist - self._near) / c.proximity_dist).clamp(0.0, 1.0) * c.rew_proximity
        self._episode_sums["new_room"] += r_room
        self._episode_sums["proximity"] += r_prox
        return super()._get_rewards() + r_room + r_prox

    # ------------------------------------------------------------------
    # Actuation: autopilot collision prevention on top of the base velocity command
    # ------------------------------------------------------------------

    def _pre_physics_step(self, actions: torch.Tensor):
        super()._pre_physics_step(actions)
        c = self.cfg
        if not c.collision_prevention:
            return
        h = self._n_horiz
        rays = self._rays(self._local_pos())
        rays = rays + torch.randn_like(rays) * c.range_noise_std  # the autopilot uses the measured ranges
        v = self._vel_cmd_w
        v_allow = ((rays[:, :h] - c.cp_margin) / c.cp_time).clamp(min=0.0)  # [N, H]
        for k in range(h):  # remove the part of the horizontal command toward beam k above its allowed speed
            u = self._ray_dirs[k, :2]
            excess = ((v[:, :2] * u).sum(-1) - v_allow[:, k]).clamp(min=0.0)
            v[:, :2] -= excess.unsqueeze(-1) * u
        v[:, 2] = torch.minimum(v[:, 2], ((rays[:, h] - c.cp_margin) / c.cp_time).clamp(min=0.0))
        v[:, 2] = torch.maximum(v[:, 2], -((rays[:, h + 1] - c.cp_margin_down) / c.cp_time).clamp(min=0.0))

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------

    def _get_observations(self) -> dict:
        c, n, d = self.cfg, self.num_envs, self.device
        pos = self._local_pos()
        vel = self._robot.data.root_lin_vel_w
        vel_obs = (vel + torch.randn_like(vel) * c.velocity_noise_std) / self._speed_scale
        if c.position_fix_interval == 1:  # drifting odometry, no absolute fixes
            odom = pos[:, :2] + self._odom_bias + torch.randn_like(self._odom_bias) * c.odom_noise_std
            fix_flag = torch.ones(n, 1, device=d)
        else:
            due = self._ep_steps >= self._next_fix
            gap = torch.empty(n, device=d).uniform_(*c.fix_gap_s)
            black = torch.rand(n, device=d) < c.fix_blackout_prob
            gap = torch.where(black, torch.empty(n, device=d).uniform_(*c.fix_blackout_s), gap)
            steps = (gap / self.step_dt).round().long().clamp(min=1)
            self._next_fix = torch.where(due, self._ep_steps + steps, self._next_fix)
            fix_flag = due.float().unsqueeze(-1)
            odom = (pos[:, :2] + torch.randn_like(pos[:, :2]) * c.position_fix_noise_std) * fix_flag
        rays = self._rays(pos)
        nb = c.range_sensor_beams
        rng = ((rays[:, :nb] + torch.randn_like(rays[:, :nb]) * c.range_noise_std) / c.range_sensor_max).clamp(0.0, 1.0)
        self._down_gap = rays[:, nb]  # true distance to the surface below
        height = rays[:, nb:nb + 1] + torch.randn_like(rays[:, nb:nb + 1]) * c.altimeter_noise_std
        obs = torch.cat(
            [vel_obs, odom / (c.area_size / 2), fix_flag, height / c.altitude_max, self._battery.unsqueeze(-1),
             self._detection_obs, rng, self._actions],
            dim=-1,
        )
        self._delay.push(obs)
        self._stack.push(self._delay.oldest)
        if not c.privileged_obs:
            return {"policy": self._stack.stacked}
        half = c.area_size / 2
        priv = [pos[:, :2] / half]
        if c.privileged_obs == "state":
            rel = (self._victims_xy - pos[:, None, :2]) * (~self._found).unsqueeze(-1)
            priv += [self._wind_w[:, :2] / self._robot_weight, rel.flatten(1) / half, self._found.float(),
                     self._det_count.float() / c.victim_confirm_detections, self._dropout.float().unsqueeze(-1),
                     self._covered.float()]
        return {"policy": torch.cat([self._stack.stacked, *priv], dim=-1)}

    # ------------------------------------------------------------------
    # Reset: new building, robot at its home
    # ------------------------------------------------------------------

    def _reset_idx(self, env_ids: torch.Tensor | None):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self._robot._ALL_INDICES
        # episode statistics of the building-specific metrics (before the base class clears the state)
        if hasattr(self, "_victim_room"):
            f, r, ut = self._found[env_ids], self._victim_room[env_ids], self._under_table[env_ids]
            other = r > 0
            extra = {
                "Metrics/rooms_visited": self._rooms_visited[env_ids].float().sum(-1).mean().item(),
                "Metrics/reached_other_room": self._rooms_visited[env_ids, 1:].any(-1).float().mean().item(),
            }
            if other.any():
                extra["Metrics/found_frac_other_rooms"] = (f & other).sum().item() / other.sum().item()
            if (~other).any():
                extra["Metrics/found_frac_home_room"] = (f & ~other).sum().item() / (~other).sum().item()
            if ut.any():
                extra["Metrics/found_frac_under_table"] = (f & ut).sum().item() / ut.sum().item()
        else:
            extra = {}
        super()._reset_idx(env_ids)  # robot at the canonical home, hidden state cleared
        if extra:
            self.extras["log"].update(extra)
        c, d, k = self.cfg, self.device, len(env_ids)

        full = k == self.num_envs
        if self._pool is None or full or self._pool_age >= c.layout_pool_refresh_steps:
            self._pool = L.generate(c.layout_pool_size, c, d)
            self._pool_age = 0
        if full and k <= c.layout_pool_size:
            idx = torch.arange(k, device=d)  # distinct layouts for a full reset (evaluation episodes)
        else:
            idx = torch.randint(0, c.layout_pool_size, (k,), device=d)
        lay = L.take(self._pool, idx)
        self._boxes[env_ids] = lay.boxes
        self._box_on[env_ids] = lay.box_on
        self._box_kind[env_ids] = lay.box_kind
        self._pillars[env_ids] = lay.pillars
        self._pillar_on[env_ids] = lay.pillar_on
        self._victim_pts[env_ids] = lay.victims
        self._victims_xy[env_ids] = lay.victims[..., :2].mean(2)
        self._under_table[env_ids] = lay.under_table
        self._doors[env_ids] = lay.doors
        self._door_on[env_ids] = lay.door_on
        self._layout_kind[env_ids] = lay.kind
        self._canon[env_ids] = torch.stack([lay.y1, lay.y2, lay.x2, lay.rot.float()], -1)
        self._victim_room[env_ids] = L.room_of(self._victims_xy[env_ids], lay)
        self._rooms_visited[env_ids] = False
        self._rooms_visited[env_ids, 0] = True
        self._next_fix[env_ids] = 0
        self._layout_log = {"victim_place_failures": int(lay.victim_fail.sum())}

        # robot at the (rotated) home
        home = torch.cat([lay.home, torch.full((k, 1), c.spawn_altitude, device=d)], -1)
        self._home_w[env_ids] = home
        root = self._robot.data.default_root_state[env_ids].clone()
        root[:, :3] = home + self._terrain.env_origins[env_ids]
        root[:, 7:] = 0.0
        self._robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(root[:, 7:], env_ids)

    # ------------------------------------------------------------------
    # Debug visualisation: walls / debris as scaled cubes, pillars, victim body points
    # ------------------------------------------------------------------

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "_box_markers"):
                mat = lambda rgb: sim_utils.PreviewSurfaceCfg(diffuse_color=rgb)  # noqa: E731
                self._box_markers = VisualizationMarkers(VisualizationMarkersCfg(
                    prim_path="/Visuals/UavSarIndoor/boxes",
                    markers={
                        "outer": sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=mat((0.55, 0.55, 0.6))),
                        "partition": sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=mat((0.7, 0.7, 0.75))),
                        "wall_piece": sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=mat((0.6, 0.45, 0.4))),
                        "box": sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=mat((0.55, 0.35, 0.15))),
                        "table": sim_utils.CuboidCfg(size=(1.0, 1.0, 1.0), visual_material=mat((0.85, 0.7, 0.45))),
                    },
                ))
                self._pillar_markers = VisualizationMarkers(VisualizationMarkersCfg(
                    prim_path="/Visuals/UavSarIndoor/pillars",
                    markers={"pillar": sim_utils.CylinderCfg(radius=self.cfg.pillar_radius,
                                                             height=self.cfg.ceiling_altitude, axis="Z",
                                                             visual_material=mat((0.6, 0.6, 0.6)))},
                ))
                self._victim_markers = VisualizationMarkers(VisualizationMarkersCfg(
                    prim_path="/Visuals/UavSarIndoor/victims",
                    markers={"missing": sim_utils.SphereCfg(radius=0.1, visual_material=mat((1.0, 0.1, 0.1))),
                             "found": sim_utils.SphereCfg(radius=0.1, visual_material=mat((0.1, 1.0, 0.1)))},
                ))
            for m in (self._box_markers, self._pillar_markers, self._victim_markers):
                m.set_visibility(True)
        elif hasattr(self, "_box_markers"):
            for m in (self._box_markers, self._pillar_markers, self._victim_markers):
                m.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not hasattr(self, "_boxes"):
            return
        o = self._terrain.env_origins
        b = self._boxes
        centre = (b[..., :3] + b[..., 3:]) / 2 + o.unsqueeze(1)
        size = (b[..., 3:] - b[..., :3]).clamp(min=1e-3)
        off = ~self._box_on
        centre[off] = centre[off] * 0 - 50.0
        size[off] = 1e-3
        self._box_markers.visualize(translations=centre.view(-1, 3), scales=size.view(-1, 3),
                                    marker_indices=self._box_kind.view(-1))
        if self._pillars.shape[1]:
            p = torch.zeros(self.num_envs, self._pillars.shape[1], 3, device=self.device)
            p[..., :2] = self._pillars
            p += o.unsqueeze(1)
            p[..., 2] = torch.where(self._pillar_on, self.cfg.ceiling_altitude / 2, -50.0)
            self._pillar_markers.visualize(translations=p.view(-1, 3))
        v = self._victim_pts + o.view(-1, 1, 1, 3)
        found = self._found.unsqueeze(-1).expand(-1, -1, 2)
        self._victim_markers.visualize(translations=v.reshape(-1, 3), marker_indices=found.reshape(-1).long())
