"""Classical (non-learned) baselines for the UAV SAR task, vectorised over all envs in torch.

They act on the SAME observation as the RL policies (noisy velocity, position fix every 2 s, altitude, detection
channel with misses / false positives / unflagged dropout, 8 range beams), except the privileged variant.
No Isaac import here, so the logic can be unit-tested on fake observations.

    lawnmower         boustrophedon sweep + detect-then-hover-to-confirm; dead-reckoned position; obstacle memory
                      built from the range beams (B1)
    lawnmower_nohover the same sweep without the confirm step (shows why hover-to-confirm is needed)
    belief            probabilistic search: per-cell victim belief updated from non-detections, greedy
                      "probability / distance" target selection, same confirm step (B2)
    lawnmower_priv    B1 with TRUE position and the TRUE pillar positions (privileged upper bound, B3)

Confirm step (all but nohover): two detections within 0.5 s and 1 m make a candidate; the drone flies there
and hovers until it has seen 3 detections spaced >= 1 s (the env's own confirmation rule), then remembers the
location and ignores later detections there. A candidate with no further detection for 3 s is dropped
(false alarm). The drone never observes whether a victim was actually confirmed.

Outdoor task (uav_sar_outdoor_env.py) support, which leaves the 12 m behaviour unchanged:
- step counts in BaselineCfg are given at the 12 m task's 20 Hz and rescaled to the env's decision rate;
- detection offsets use the env's detection_rel_scale; altitude-dependent Pd (detect_level_*) in the belief update;
- remembered obstacles stay valid at and below the altitude they were seen at (+2 m): obstacles stand on the ground,
  but a drone that climbs above that altitude may have climbed above the obstacle, so it relies on the lidar again;
- descents stop with 3 m of clearance left (outdoor downward clearance sensor);
- descent commands are scaled by max_speed_down; optional speed cap low_speed below low_alt;
- the privileged variant gets the env's active-obstacle mask and heights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import torch

SEARCH, GOTO = 0, 1


@dataclass
class BaselineCfg:
    kind: str = "lawnmower"  # lawnmower | lawnmower_nohover | belief | lawnmower_priv
    altitude: float = 1.25
    confirm_altitude: float = -1.0  # altitude while confirming a candidate (< 0: same as altitude)
    lane_spacing: float = 1.8
    cruise_speed: float = 2.0
    # confirm step
    pair_window_steps: int = 10
    pair_dist: float = 1.0
    confirm_hits: int = 3
    hit_spacing_steps: int = 20
    extra_dwell_steps: int = 10
    lost_steps: int = 60
    max_candidate_steps: int = 240
    confirmed_radius: float = 1.0
    reach_radius: float = 0.4  # waypoint reached (raise at high speed: one step covers speed x 0.05 s)
    # obstacle avoidance
    avoid_radius: float = 1.0
    avoid_gain: float = 2.5
    # safety layer: never approach an obstacle, or the out-of-bounds line, faster than the drone can stop
    # (reaction delay brake_delay, then braking at brake_accel); <= 0 disables it
    brake_accel: float = 5.0
    brake_delay: float = 0.3
    brake_margin: float = 0.15
    brake_range: float = 4.0  # apply the braking limit to remembered obstacles closer than this (m)
    memory_range: float = 1e9  # remember only range returns closer than this (outdoor sectors: 10 deg wide)
    forward_brake: bool = False  # also brake on the current scan's returns ahead (sectors within 15 deg of travel)
    memory_merge: float = 0.4  # a new return closer than this to a remembered point is the same obstacle (m)
    brake_worst_only: bool = False  # brake for the single worst remembered point instead of the sum over all points
    wall_buffer: float = 0.5  # stay this far inside the out-of-bounds line
    wall_band: float = 2.0  # within this distance of the out-of-bounds line, push back inward (wind drift)
    wall_gain: float = 1.0
    lookahead: float = 3.0  # lawnmower: aim this far ahead ON the sweep line (corrects sideways drift)
    # belief search
    cell: float = 0.5
    belief_prior: float = 0.05
    belief_pd_scale: float = 0.3
    belief_dist_scale: float = 2.0
    replan_steps: int = 20
    # coarse belief cells (km scale): update every cell the footprint touches, by the share of the cell it covers
    cell_fraction: bool = False
    # outdoor options (defaults leave the 12 m task unchanged)
    memory_points: int = 48  # remembered obstacle points per env (ring buffer)
    low_alt: float = -1.0  # below this altitude ...
    low_speed: float = -1.0  # ... cap the horizontal speed at this (< 0: off)
    # change altitude away from obstacles: climb straight up to climb_alt before moving sideways, and reach the
    # point above a candidate before descending to confirm it (< 0: off)
    climb_alt: float = -1.0
    extra: dict = field(default_factory=dict)


STEP_FIELDS = ("pair_window_steps", "hit_spacing_steps", "extra_dwell_steps", "lost_steps", "max_candidate_steps",
               "replan_steps")


class SarBaseline:
    def __init__(self, cfg: BaselineCfg, env_cfg, num_envs: int, device, step_dt: float):
        k = 0.05 / step_dt  # step counts are given at 20 Hz
        if abs(k - 1.0) > 1e-6:
            cfg = replace(cfg, **{f: max(1, int(round(getattr(cfg, f) * k))) for f in STEP_FIELDS})
        self.c, self.e, self.n, self.d, self.dt = cfg, env_cfg, num_envs, device, step_dt
        e, n, d = env_cfg, num_envs, device
        self.rel_scale = getattr(e, "detection_rel_scale", e.range_sensor_max)
        self.zgate = getattr(e, "lidar_fov_down_deg", None)  # outdoor: obstacles have heights
        self.down_idx = 12 + e.range_sensor_beams + 3 if hasattr(e, "down_range_max") else None
        self.speed_down = getattr(e, "max_speed_down", e.max_speed_z)
        self.levels = None
        if hasattr(e, "detect_level_alt"):
            self.levels = [torch.tensor(v, device=d) for v in (e.detect_level_alt, e.detect_level_pd)]
        self.priv = cfg.kind == "lawnmower_priv"
        self.hover = cfg.kind != "lawnmower_nohover"
        self.speed_scale = torch.tensor([e.max_speed_xy, e.max_speed_xy, e.max_speed_z], device=d)
        ang = torch.arange(e.range_sensor_beams, device=d, dtype=torch.float) * (2 * math.pi / e.range_sensor_beams)
        self.beam_dirs = torch.stack([torch.cos(ang), torch.sin(ang)], -1)
        self.half = e.area_size / 2 - 0.5  # victims are sampled in [-half, half]
        self.waypoints = self._lawnmower_waypoints()
        if cfg.kind == "belief":
            g = int(round(e.area_size / cfg.cell))
            ctr = (torch.arange(g, device=d, dtype=torch.float) + 0.5) * cfg.cell - e.area_size / 2
            gx, gy = torch.meshgrid(ctr, ctr, indexing="ij")
            self.cells = torch.stack([gx.flatten(), gy.flatten()], -1)  # [G,2]
        self.M, self.P = 16, cfg.memory_points  # remembered confirmed locations / obstacle points per env
        self.est = torch.zeros(n, 2, device=d)
        self.mode = torch.zeros(n, dtype=torch.long, device=d)
        self.t = torch.zeros(n, dtype=torch.long, device=d)
        self.wp = torch.zeros(n, dtype=torch.long, device=d)
        self.pend_xy = torch.zeros(n, 2, device=d)
        self.pend_t = torch.full((n,), -10**6, dtype=torch.long, device=d)
        self.cand = torch.zeros(n, 2, device=d)
        self.cand_t0 = torch.zeros(n, dtype=torch.long, device=d)
        self.hits = torch.zeros(n, dtype=torch.long, device=d)
        self.last_hit = torch.full((n,), -10**6, dtype=torch.long, device=d)
        self.last_det = torch.zeros(n, dtype=torch.long, device=d)
        self.conf = torch.zeros(n, self.M, 2, device=d)
        self.conf_ok = torch.zeros(n, self.M, dtype=torch.bool, device=d)
        self.obs_pts = torch.zeros(n, self.P, 2, device=d)
        self.obs_ok = torch.zeros(n, self.P, dtype=torch.bool, device=d)
        self.obs_z = torch.zeros(n, self.P, device=d)
        self.obs_rng = torch.zeros(n, self.P, device=d)  # range at which each remembered point was seen
        self.obs_ptr = torch.zeros(n, dtype=torch.long, device=d)
        self.target = torch.zeros(n, 2, device=d)
        self.start_xy = torch.zeros(n, 2, device=d)
        if cfg.kind == "belief":
            self.belief = torch.zeros(n, self.cells.shape[0], device=d)
        self.reset(torch.arange(n, device=d))

    # ------------------------------------------------------------------
    def _lawnmower_waypoints(self) -> torch.Tensor:
        """Two boustrophedon passes (the second offset by half a lane), from the home side (y < 0) upward."""
        c, h = self.c, self.half
        pts = []
        for offset in (0.0, 0.5):
            ys, y = [], -h + c.lane_spacing * (0.25 + offset)
            while y <= h + 1e-6:
                ys.append(y)
                y += c.lane_spacing
            for i, y in enumerate(ys):
                xs = (-h, h) if i % 2 == 0 else (h, -h)
                pts += [(xs[0], y), (xs[1], y)]
        return torch.tensor(pts, device=self.d, dtype=torch.float)

    def reset(self, ids: torch.Tensor):
        if len(ids) == 0:
            return
        self.est[ids] = torch.tensor([0.0, self.e.home_offset_y], device=self.d)
        self.mode[ids] = SEARCH
        self.t[ids] = 0
        self.wp[ids] = 0
        self.pend_t[ids] = -10**6
        self.hits[ids] = 0
        self.last_hit[ids] = -10**6
        self.conf_ok[ids] = False
        self.obs_ok[ids] = False
        self.obs_ptr[ids] = 0
        self.target[ids] = self.waypoints[0]
        self.start_xy[ids] = torch.tensor([0.0, self.e.home_offset_y], device=self.d)
        if self.c.kind == "belief":
            prior = torch.full((len(ids), self.cells.shape[0]), self.c.belief_prior, device=self.d)
            inside = (self.cells.abs() <= self.half + self.c.cell / 2).all(-1)
            home = torch.tensor([0.0, self.e.home_offset_y], device=self.d)
            near_home = torch.linalg.norm(self.cells - home, dim=-1) < self.e.victim_min_dist_from_home - 0.5
            prior[:, ~inside | near_home] = 0.0
            self.belief[ids] = prior

    # ------------------------------------------------------------------
    def _pd_alt(self, alt: torch.Tensor) -> torch.Tensor:
        """Outdoor detection probability vs altitude (the env's piecewise-linear levels)."""
        x, y = self.levels
        a = alt.clamp(float(x[0]), float(x[-1]))
        i = torch.searchsorted(x, a.contiguous(), right=True).clamp(1, len(x) - 1)
        return y[i - 1] + (y[i] - y[i - 1]) * (a - x[i - 1]) / (x[i] - x[i - 1])

    def act(self, obs: torch.Tensor, true_pos: torch.Tensor | None = None,
            true_obstacles: torch.Tensor | None = None, true_obstacles_ok: torch.Tensor | None = None) -> torch.Tensor:
        c, e = self.c, self.e
        self.t += 1
        nb = e.range_sensor_beams
        vel = obs[:, 0:3] * self.speed_scale
        fix = obs[:, 3:5] * (e.area_size / 2)
        has_fix = obs[:, 5] > 0.5
        alt = obs[:, 6] * e.altitude_max
        det = obs[:, 8] > 0.5
        rel = obs[:, 9:11] * self.rel_scale
        beams = obs[:, 12:12 + nb] * e.range_sensor_max

        # -- position estimate
        if self.priv:
            self.est = true_pos[:, :2].clone()
        else:
            self.est = self.est + vel[:, :2] * self.dt
            self.est = torch.where(has_fix.unsqueeze(-1), fix, self.est)

        # -- obstacle memory
        if self.priv:
            pts = true_obstacles
            ok = torch.ones(pts.shape[:2], dtype=torch.bool, device=self.d) if true_obstacles_ok is None \
                else true_obstacles_ok
        else:
            for b in range(nb):
                hit = beams[:, b] < min(e.range_sensor_max - 0.1, c.memory_range)
                p = self.est + (beams[:, b] + e.obstacle_radius).unsqueeze(-1) * self.beam_dirs[b]
                dmin, jmin = torch.where(self.obs_ok, torch.linalg.norm(self.obs_pts - p.unsqueeze(1), dim=-1),
                                         torch.full_like(self.obs_ok, 1e6, dtype=torch.float)).min(-1)
                new = hit & (dmin > c.memory_merge)
                if c.memory_merge > 0.4:  # outdoor: a closer (more precise) sighting replaces the merged point
                    ar = torch.arange(self.n, device=self.d)
                    better = hit & ~new & (beams[:, b] < self.obs_rng[ar, jmin])
                    rb = torch.nonzero(better).squeeze(-1)
                    self.obs_pts[rb, jmin[rb]] = p[rb]
                    self.obs_rng[rb, jmin[rb]] = beams[rb, b]
                    self.obs_z[rb, jmin[rb]] = torch.maximum(self.obs_z[rb, jmin[rb]], alt[rb])
                idx = self.obs_ptr % self.P
                rows = torch.nonzero(new).squeeze(-1)
                self.obs_pts[rows, idx[rows]] = p[rows]
                self.obs_ok[rows, idx[rows]] = True
                self.obs_z[rows, idx[rows]] = alt[rows]
                self.obs_rng[rows, idx[rows]] = beams[rows, b]
                self.obs_ptr += new.long()
            pts, ok = self.obs_pts, self.obs_ok
            if self.zgate is not None:  # outdoor: seen at altitude z => it stands at least up to about z
                ok = ok & (alt.unsqueeze(-1) <= self.obs_z + 2.0)

        # -- detections (ignore those at already-confirmed locations)
        dpos = self.est + rel
        near_conf = (self.conf_ok & (torch.linalg.norm(self.conf - dpos.unsqueeze(1), dim=-1) < c.confirmed_radius)).any(-1)
        det = det & ~near_conf

        if self.hover:
            searching = self.mode == SEARCH
            paired = det & searching & ((self.t - self.pend_t) <= c.pair_window_steps) & (
                torch.linalg.norm(dpos - self.pend_xy, dim=-1) < c.pair_dist)
            start = paired
            self.cand = torch.where(start.unsqueeze(-1), 0.5 * (dpos + self.pend_xy), self.cand)
            self.mode = torch.where(start, torch.full_like(self.mode, GOTO), self.mode)
            self.cand_t0 = torch.where(start, self.t, self.cand_t0)
            self.hits = torch.where(start, torch.ones_like(self.hits), self.hits)
            self.last_hit = torch.where(start, self.t, self.last_hit)
            self.last_det = torch.where(start, self.t, self.last_det)
            newpend = det & searching & ~paired
            self.pend_xy = torch.where(newpend.unsqueeze(-1), dpos, self.pend_xy)
            self.pend_t = torch.where(newpend, self.t, self.pend_t)

            going = (self.mode == GOTO) & ~start
            near = det & going & (torch.linalg.norm(dpos - self.cand, dim=-1) < 1.2 * c.pair_dist)
            self.cand = torch.where(near.unsqueeze(-1), 0.8 * self.cand + 0.2 * dpos, self.cand)
            self.last_det = torch.where(near, self.t, self.last_det)
            spaced = near & ((self.t - self.last_hit) >= c.hit_spacing_steps)
            self.hits += spaced.long()
            self.last_hit = torch.where(spaced, self.t, self.last_hit)
            done = going & (self.hits >= c.confirm_hits) & ((self.t - self.last_hit) >= c.extra_dwell_steps)
            timeout = going & ((self.t - self.cand_t0) >= c.max_candidate_steps)
            lost = going & ((self.t - self.last_det) >= c.lost_steps)
            remember = done | timeout
            if remember.any():
                rows = torch.nonzero(remember).squeeze(-1)
                slot = (~self.conf_ok[rows]).float().argmax(-1)  # first free slot (slot 0 if full)
                self.conf[rows, slot] = self.cand[rows]
                self.conf_ok[rows, slot] = True
                if c.kind == "belief":
                    clear = torch.linalg.norm(self.cells.unsqueeze(0) - self.cand[rows].unsqueeze(1), dim=-1) < max(
                        0.75, 1.5 * c.cell)
                    self.belief[rows] = torch.where(clear, torch.zeros_like(self.belief[rows]), self.belief[rows])
            back = remember | lost
            self.mode = torch.where(back, torch.full_like(self.mode, SEARCH), self.mode)
            self.pend_t = torch.where(back, torch.full_like(self.pend_t, -10**6), self.pend_t)

        # -- search target
        if c.kind == "belief":
            r_fp = (alt.clamp(min=0.05) * math.tan(math.radians(e.sensor_half_fov_deg))).unsqueeze(-1)
            dist = torch.linalg.norm(self.cells.unsqueeze(0) - self.est.unsqueeze(1), dim=-1)  # [N,G]
            if self.levels is None:
                alt_f = (1.0 - e.detect_altitude_decay * (alt - e.detect_altitude_ref).clamp(min=0.0)).clamp(min=0.3)
                pd = (e.detect_prob_max * (1.0 - 0.5 * dist / r_fp) * alt_f.unsqueeze(-1)).clamp(min=0.0)
                pd_cell = e.detect_prob_max * 0.5 * alt_f.unsqueeze(-1)
            else:  # outdoor: uniform inside the footprint
                pd = self._pd_alt(alt).unsqueeze(-1).expand_as(dist)
                pd_cell = self._pd_alt(alt).unsqueeze(-1)
            if c.cell_fraction:
                share = (math.pi * r_fp**2 / c.cell**2).clamp(max=1.0)
                pd = (pd_cell * share).expand_as(dist)
                pd = torch.where(dist < r_fp + c.cell / 2, pd * c.belief_pd_scale, torch.zeros_like(pd))
            else:
                pd = torch.where(dist < r_fp, pd * c.belief_pd_scale, torch.zeros_like(pd))
            upd = ~det.unsqueeze(-1)  # a detection is handled by the confirm step instead
            b = self.belief
            nb_ = b * (1 - pd) / (b * (1 - pd) + (1 - b)).clamp(min=1e-9)
            self.belief = torch.where(upd, nb_, b)
            replan = (self.mode == SEARCH) & (((self.t % c.replan_steps) == 0)
                                             | (torch.linalg.norm(self.target - self.est, dim=-1) < c.reach_radius))
            if replan.any():
                score = self.belief / (1.0 + dist / c.belief_dist_scale)
                best = score.argmax(-1)
                self.target = torch.where(replan.unsqueeze(-1), self.cells[best], self.target)
        else:
            reached = (self.mode == SEARCH) & (
                torch.linalg.norm(self.waypoints[self.wp] - self.est, dim=-1) < c.reach_radius)
            self.wp = torch.where(reached, (self.wp + 1) % len(self.waypoints), self.wp)
            # pure pursuit along the current sweep segment instead of flying straight at its far end
            b = self.waypoints[self.wp]
            a_ = torch.where((self.wp == 0).unsqueeze(-1), self.start_xy, self.waypoints[self.wp - 1])
            seg = b - a_
            seg_len = torch.linalg.norm(seg, dim=-1, keepdim=True).clamp(min=1e-6)
            along = ((self.est - a_) * seg).sum(-1, keepdim=True) / seg_len
            look = torch.clamp(along + c.lookahead, max=seg_len)
            pursuit = a_ + seg / seg_len * look
            self.target = torch.where((self.mode == SEARCH).unsqueeze(-1), pursuit, self.target)
        goal = torch.where((self.mode == GOTO).unsqueeze(-1), self.cand, self.target)
        goal = goal.clamp(-self.half, self.half)

        # -- velocity command: go to goal, slow down near it, avoid remembered obstacles (repel + slide)
        to_goal = goal - self.est
        dist = torch.linalg.norm(to_goal, dim=-1, keepdim=True).clamp(min=1e-6)
        speed = torch.clamp(1.5 * dist, max=c.cruise_speed)
        v = to_goal / dist * speed
        rel_o = self.est.unsqueeze(1) - pts  # [N,P,2] pointing away from the obstacle
        do = torch.linalg.norm(rel_o, dim=-1).clamp(min=1e-3)
        clear = do - e.obstacle_radius - e.drone_radius
        w = torch.where(ok & (clear < c.avoid_radius), (c.avoid_radius - clear) / c.avoid_radius,
                        torch.zeros_like(do))
        away = rel_o / do.unsqueeze(-1)
        rep = (w.unsqueeze(-1) * away).sum(1)
        tang = torch.stack([-away[..., 1], away[..., 0]], -1)
        side = torch.sign((tang * v.unsqueeze(1)).sum(-1, keepdim=True) + 1e-3)  # slide the way we are going
        slide = (w.unsqueeze(-1) * tang * side).sum(1)
        v = v + c.avoid_gain * (rep + slide)
        vn = torch.linalg.norm(v, dim=-1, keepdim=True).clamp(min=1e-6)
        vmax = torch.full_like(vn, c.cruise_speed)
        if c.low_speed > 0:
            vmax = torch.where(alt.unsqueeze(-1) < c.low_alt, vmax.clamp(max=c.low_speed), vmax)
        v = v * torch.clamp(vmax / vn, max=1.0)
        if c.brake_accel > 0:
            a, tau = c.brake_accel, c.brake_delay
            stop_speed = lambda clr: a * (-tau + torch.sqrt(tau**2 + 2.0 * clr.clamp(min=0.0) / a))
            toward = -away  # [N,P,2] unit vectors to each remembered (or, B3, known) pillar
            approach = (v.unsqueeze(1) * toward).sum(-1)
            excess = (approach - stop_speed(clear - c.brake_margin)).clamp(min=0.0)
            excess = torch.where(ok & (clear < c.brake_range), excess, torch.zeros_like(excess))
            if c.brake_worst_only:  # many points of one obstacle must not add up to a backward push
                k = excess.argmax(1)
                ar = torch.arange(v.shape[0], device=v.device)
                v = v - excess[ar, k].unsqueeze(-1) * toward[ar, k]
            else:
                v = v - (excess.unsqueeze(-1) * toward).sum(1)
            if c.forward_brake:  # current scan: the nearest return within 15 deg of the direction of travel
                spd = torch.linalg.norm(v, dim=-1).clamp(min=1e-6)
                cosang = (self.beam_dirs @ (v / spd.unsqueeze(-1)).T).T  # [N,B]
                ahead = torch.where(cosang > math.cos(math.radians(15.0)), beams, torch.full_like(beams, 1e9))
                fwd = ahead.min(-1).values
                vmax_f = stop_speed(fwd - e.drone_radius - c.brake_margin)
                v = v * torch.clamp(vmax_f / spd, max=1.0).unsqueeze(-1)
            edge = e.area_size / 2 + e.out_of_area_margin - c.wall_buffer  # the arena size is known
            for axis in (0, 1):  # push back inward near the edge (wind drifts a drone holding v = 0)
                for sgn in (1.0, -1.0):
                    depth = (c.wall_band - (edge - sgn * self.est[:, axis])).clamp(min=0.0)
                    v[:, axis] = v[:, axis] - sgn * c.wall_gain * depth
            for axis in (0, 1):
                for sgn in (1.0, -1.0):
                    over = (sgn * v[:, axis] - stop_speed(edge - sgn * self.est[:, axis])).clamp(min=0.0)
                    v[:, axis] = v[:, axis] - sgn * over
        z_goal = torch.full_like(alt, c.altitude)
        if c.confirm_altitude > 0:
            z_goal = torch.where(self.mode == GOTO, torch.full_like(alt, c.confirm_altitude), z_goal)
        vz = torch.clamp(1.5 * (z_goal - alt), -self.speed_down, e.max_speed_z)
        if c.climb_alt > 0:
            climbing = (z_goal > alt + 2.0) & (alt < c.climb_alt)
            v = torch.where(climbing.unsqueeze(-1), torch.zeros_like(v), v)
            far = torch.linalg.norm(goal - self.est, dim=-1) > 2.0
            vz = torch.where((vz < 0) & far & (alt > c.climb_alt - 5.0), torch.zeros_like(vz), vz)
        if self.down_idx is not None:  # never descend onto something: stop with 3 m of clearance left
            below = obs[:, self.down_idx] * e.down_range_max
            vz = torch.where(vz < 0, torch.maximum(vz, -(below - 3.0).clamp(min=0.0)), vz)
        az = torch.where(vz < 0, vz / self.speed_down, vz / e.max_speed_z)
        act = torch.cat([v / e.max_speed_xy, az.unsqueeze(-1)], -1)
        return act.clamp(-1.0, 1.0)
