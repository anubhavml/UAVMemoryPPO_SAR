# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Damaged indoor building (Paper 1 task v2): random layouts and analytic geometry, pure torch (no Isaac import).


Geometry, env-local, floor at z = 0:
  boxes    [k, B, 6] axis-aligned [xmin, ymin, zmin, xmax, ymax, zmax]: outer walls, partition segments, broken wall
           pieces, furniture boxes, table tops (thin slabs, legs not modelled); box_on masks unused slots
  pillars  [k, P, 2] full-height vertical cylinders (radius cfg.pillar_radius); pillar_on masks unused slots
Layout (canonical frame, then rotated by a random multiple of 90 deg so home can be at any wall):
  2 rooms = 1 straight partition across the building (1 door); 3 rooms = 2 partitions (2 doors), either two in a row
  ("row") or one across and one splitting the far half ("T"). Every room >= min_room_width, one route to every room.
  Doors: 1 per partition, door_width wide, not in a corner, with a clear zone (no debris) on both sides.
Victims: two body points (head, feet) victim_length apart at victim_z; with prob victim_under_table_prob one point
  is under a table top and the other outside it (partly hidden); never fully hidden, never inside furniture.

All functions are vectorised over envs; the env calls generate() at reset and the ray / segment / sphere tests every
policy step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

KIND_OUTER, KIND_PARTITION, KIND_WALL_PIECE, KIND_BOX, KIND_TABLE = 0, 1, 2, 3, 4
LAYOUT_TWO, LAYOUT_ROW, LAYOUT_T = 0, 1, 2


def scaled_range(rng: tuple, s: float) -> tuple[int, int]:
    """Object-count range scaled by the debris factor (round half up)."""
    return int(math.floor(rng[0] * s + 0.5)), int(math.floor(rng[1] * s + 0.5))


def buffer_sizes(cfg) -> tuple[int, int]:
    """(boxes, pillars) buffer sizes: 4 outer walls + 4 partition segments + the maximum debris counts."""
    s = cfg.debris_scale
    b = 8 + sum(scaled_range(r, s)[1] for r in (cfg.num_wall_pieces, cfg.num_boxes, cfg.num_tables))
    return b, scaled_range(cfg.num_pillars, s)[1]


@dataclass
class Layout:
    boxes: torch.Tensor  # [k, B, 6]
    box_on: torch.Tensor  # [k, B] bool
    box_kind: torch.Tensor  # [k, B] long
    pillars: torch.Tensor  # [k, P, 2]
    pillar_on: torch.Tensor  # [k, P] bool
    home: torch.Tensor  # [k, 2]
    victims: torch.Tensor  # [k, V, 2, 3] two body points
    under_table: torch.Tensor  # [k, V] bool
    doors: torch.Tensor  # [k, 2, 4] door rectangles [xmin, ymin, xmax, ymax] (opening in the wall)
    door_on: torch.Tensor  # [k, 2] bool
    kind: torch.Tensor  # [k] LAYOUT_TWO / ROW / T
    y1: torch.Tensor  # [k] canonical partition 1 (along x)
    y2: torch.Tensor  # [k] canonical partition 2 (row layout, along x)
    x2: torch.Tensor  # [k] canonical partition 2 (T layout, along y, north of y1)
    rot: torch.Tensor  # [k] quarter turns applied after the canonical layout
    victim_fail: torch.Tensor  # [k] victims that had to be placed without a valid candidate (should be 0)


# ----------------------------------------------------------------------------------------------------------------------
# rotations by quarter turns (boxes stay axis-aligned)
# ----------------------------------------------------------------------------------------------------------------------


def rotate_xy(xy: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """Rotate points [k, ..., 2] by rot[k] quarter turns counter-clockwise about the origin."""
    r = rot.view(-1, *([1] * (xy.dim() - 1)))
    x, y = xy[..., 0:1], xy[..., 1:2]
    out = torch.where(r == 1, torch.cat([-y, x], -1), xy)
    out = torch.where(r == 2, torch.cat([-x, -y], -1), out)
    return torch.where(r == 3, torch.cat([y, -x], -1), out)


def rotate_rects(rect: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """Rotate axis-aligned rectangles [k, n, 4] = [x0, y0, x1, y1] by quarter turns; returns min/max again."""
    a = rotate_xy(rect[..., 0:2], rot)
    b = rotate_xy(rect[..., 2:4], rot)
    return torch.cat([torch.minimum(a, b), torch.maximum(a, b)], -1)


# ----------------------------------------------------------------------------------------------------------------------
# layout generation
# ----------------------------------------------------------------------------------------------------------------------


def _u(lo, hi, shape, device) -> torch.Tensor:
    """Uniform samples; lo / hi may be floats or tensors broadcastable to shape."""
    return lo + (hi - lo) * torch.rand(shape, device=device)


def _overlaps(r: torch.Tensor, rects: torch.Tensor, gaps: torch.Tensor, on: torch.Tensor) -> torch.Tensor:
    """r [k, K, 4] candidates vs rects [k, R, 4] (with required gaps [k, R], active on [k, R]) -> [k, K] any overlap."""
    a, b, g = r.unsqueeze(2), rects.unsqueeze(1), gaps.unsqueeze(1)
    ov = (a[..., 0] < b[..., 2] + g) & (a[..., 2] > b[..., 0] - g) & (a[..., 1] < b[..., 3] + g) & (a[..., 3] > b[..., 1] - g)
    return (ov & on.unsqueeze(1)).any(-1)


def _in_rects(p: torch.Tensor, rects: torch.Tensor, on: torch.Tensor, margin: float) -> torch.Tensor:
    """Points p [k, K, 2] inside any active rect [k, R, 4] grown by margin -> [k, K]."""
    a, b = p.unsqueeze(2), rects.unsqueeze(1)
    inside = ((a[..., 0] > b[..., 0] - margin) & (a[..., 0] < b[..., 2] + margin)
              & (a[..., 1] > b[..., 1] - margin) & (a[..., 1] < b[..., 3] + margin))
    return (inside & on.unsqueeze(1)).any(-1)


def _near_pillars(p: torch.Tensor, pillars: torch.Tensor, on: torch.Tensor, dist: float) -> torch.Tensor:
    d = torch.linalg.norm(p.unsqueeze(2) - pillars.unsqueeze(1), dim=-1)
    return ((d < dist) & on.unsqueeze(1)).any(-1)


def _pick_first(valid: torch.Tensor, *cands: torch.Tensor):
    """For each env take the first valid candidate (index 0 if none); returns (found [k], selected tensors)."""
    idx = valid.float().argmax(-1)
    ar = torch.arange(valid.shape[0], device=valid.device)
    return valid.any(-1), [c[ar, idx] for c in cands]


def generate(k: int, cfg, device) -> Layout:
    c, d = cfg, device
    H, t, Z = c.area_size / 2, c.wall_thickness, c.ceiling_altitude
    s = c.debris_scale
    B, P = buffer_sizes(c)
    V, K = c.num_victims, c.layout_candidates
    w_min = c.min_room_width

    # -- rooms and doors (canonical: home in the south, partition 1 along x)
    three = torch.rand(k, device=d) < c.rooms_prob_three
    t_lay = three & (torch.rand(k, device=d) < 0.5)
    kind = torch.where(t_lay, LAYOUT_T, torch.where(three, LAYOUT_ROW, LAYOUT_TWO))
    row = kind == LAYOUT_ROW
    y1 = torch.where(row, _u(-H + w_min, H - 2 * w_min, (k,), d), _u(-H + w_min, H - w_min, (k,), d))
    y2 = _u(y1 + w_min, torch.full_like(y1, H - w_min), (k,), d)
    x2 = _u(-H + w_min, H - w_min, (k,), d)
    w1 = _u(*c.door_width, (k,), d)
    w2 = _u(*c.door_width, (k,), d)
    e = c.door_corner_margin
    # door 1 along x on y1; in the T layout it opens into one of the two north rooms, away from the junction
    xd1 = _u(-H + e + w1 / 2, H - e - w1 / 2, (k,), d)
    west = torch.rand(k, device=d) < 0.5
    xd1_t = torch.where(west, _u(-H + e + w1 / 2, x2 - t / 2 - e - w1 / 2, (k,), d),
                        _u(x2 + t / 2 + e + w1 / 2, H - e - w1 / 2, (k,), d))
    xd1 = torch.where(t_lay, xd1_t, xd1)
    xd2 = _u(-H + e + w2 / 2, H - e - w2 / 2, (k,), d)  # row: along x on y2
    yd2 = _u(y1 + t / 2 + e + w2 / 2, H - e - w2 / 2, (k,), d)  # T: along y on x2

    boxes = torch.zeros(k, B, 6, device=d)
    box_on = torch.zeros(k, B, dtype=torch.bool, device=d)
    box_kind = torch.full((k, B), KIND_BOX, dtype=torch.long, device=d)
    zero, top = torch.zeros(k, device=d), torch.full((k,), Z, device=d)

    def put(i, x0, y0, z0, x1, y1_, z1, on, kd):
        boxes[:, i] = torch.stack([x0, y0, z0, x1, y1_, z1], -1)
        box_on[:, i] = on
        box_kind[:, i] = kd

    f = lambda v: torch.full((k,), float(v), device=d)  # noqa: E731
    yes = torch.ones(k, dtype=torch.bool, device=d)
    put(0, f(-H - t), f(-H - t), zero, f(H + t), f(-H), top, yes, KIND_OUTER)
    put(1, f(-H - t), f(H), zero, f(H + t), f(H + t), top, yes, KIND_OUTER)
    put(2, f(-H - t), f(-H), zero, f(-H), f(H), top, yes, KIND_OUTER)
    put(3, f(H), f(-H), zero, f(H + t), f(H), top, yes, KIND_OUTER)
    put(4, f(-H), y1 - t / 2, zero, xd1 - w1 / 2, y1 + t / 2, top, yes, KIND_PARTITION)
    put(5, xd1 + w1 / 2, y1 - t / 2, zero, f(H), y1 + t / 2, top, yes, KIND_PARTITION)
    # partition 2: row (along x at y2) or T (along y at x2, from partition 1 to the north wall)
    p2a = torch.where(row.unsqueeze(-1), torch.stack([f(-H), y2 - t / 2, xd2 - w2 / 2, y2 + t / 2], -1),
                      torch.stack([x2 - t / 2, y1 + t / 2, x2 + t / 2, yd2 - w2 / 2], -1))
    p2b = torch.where(row.unsqueeze(-1), torch.stack([xd2 + w2 / 2, y2 - t / 2, f(H), y2 + t / 2], -1),
                      torch.stack([x2 - t / 2, yd2 + w2 / 2, x2 + t / 2, f(H)], -1))
    put(6, p2a[:, 0], p2a[:, 1], zero, p2a[:, 2], p2a[:, 3], top, three, KIND_PARTITION)
    put(7, p2b[:, 0], p2b[:, 1], zero, p2b[:, 2], p2b[:, 3], top, three, KIND_PARTITION)

    doors = torch.zeros(k, 2, 4, device=d)
    doors[:, 0] = torch.stack([xd1 - w1 / 2, y1 - t / 2, xd1 + w1 / 2, y1 + t / 2], -1)
    doors[:, 1] = torch.where(row.unsqueeze(-1), torch.stack([xd2 - w2 / 2, y2 - t / 2, xd2 + w2 / 2, y2 + t / 2], -1),
                              torch.stack([x2 - t / 2, yd2 - w2 / 2, x2 + t / 2, yd2 + w2 / 2], -1))
    door_on = torch.stack([yes, three], -1)

    home = torch.stack([_u(-0.5, 0.5, (k,), d), f(-H + c.home_inset)], -1)

    # -- occupied rectangles for debris placement: walls (gap), door clear zones and home (no gap), placed debris (gap)
    n_rect = 8 + 2 + 1 + (B - 8) + P
    rects = torch.zeros(k, n_rect, 4, device=d)
    gaps = torch.zeros(k, n_rect, device=d)
    r_on = torch.zeros(k, n_rect, dtype=torch.bool, device=d)
    rects[:, :8] = boxes[:, :8][..., [0, 1, 3, 4]]
    gaps[:, :8] = c.object_gap
    r_on[:, :8] = box_on[:, :8]
    dc = c.door_clear
    dz = doors.clone()
    horiz = torch.stack([yes, row], -1)  # door opening along x (wall along x)
    dz[..., 1] = torch.where(horiz, dz[..., 1] - dc, dz[..., 1])
    dz[..., 3] = torch.where(horiz, dz[..., 3] + dc, dz[..., 3])
    dz[..., 0] = torch.where(~horiz, dz[..., 0] - dc, dz[..., 0])
    dz[..., 2] = torch.where(~horiz, dz[..., 2] + dc, dz[..., 2])
    rects[:, 8:10] = dz
    r_on[:, 8:10] = door_on
    rects[:, 10] = torch.cat([home - c.home_clear, home + c.home_clear], -1)
    r_on[:, 10] = True
    nr = 11

    # -- debris, biggest first: wall pieces, furniture boxes, tables, pillars
    pillars = torch.zeros(k, P, 2, device=d)
    pillar_on = torch.zeros(k, P, dtype=torch.bool, device=d)
    bi = 8
    plan = [("wall", c.num_wall_pieces), ("box", c.num_boxes), ("table", c.num_tables), ("pillar", c.num_pillars)]
    for name, rng in plan:
        lo, hi = scaled_range(rng, s)
        count = torch.randint(lo, hi + 1, (k,), device=d)
        for j in range(hi):
            if name == "wall":
                along_x = torch.rand(k, K, device=d) < 0.5
                ln = _u(*c.wall_piece_length, (k, K), d)
                sx, sy = torch.where(along_x, ln, t), torch.where(along_x, t, ln)
                z0, z1 = torch.zeros(k, K, device=d), _u(*c.wall_piece_height, (k, K), d)
            elif name == "box":
                sx, sy = _u(*c.box_size, (k, K), d), _u(*c.box_size, (k, K), d)
                z0, z1 = torch.zeros(k, K, device=d), _u(*c.box_height, (k, K), d)
            elif name == "table":
                sx, sy = _u(*c.table_size, (k, K), d), _u(*c.table_size, (k, K), d)
                z1 = _u(*c.table_height, (k, K), d)
                z0 = z1 - c.table_thickness
            else:
                sx = sy = torch.full((k, K), 2 * c.pillar_radius, device=d)
                z0, z1 = torch.zeros(k, K, device=d), torch.full((k, K), Z, device=d)
            cx, cy = _u(-H + sx / 2, H - sx / 2, (k, K), d), _u(-H + sy / 2, H - sy / 2, (k, K), d)
            cand = torch.stack([cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2], -1)
            valid = ~_overlaps(cand, rects[:, :nr], gaps[:, :nr], r_on[:, :nr])
            found, (r_sel, z0_sel, z1_sel) = _pick_first(valid, cand, z0, z1)
            active = found & (j < count)
            rects[:, nr] = r_sel
            gaps[:, nr] = c.object_gap
            r_on[:, nr] = active
            nr += 1
            if name == "pillar":
                pillars[:, j] = (r_sel[:, :2] + r_sel[:, 2:]) / 2
                pillar_on[:, j] = active
            else:
                kd = {"wall": KIND_WALL_PIECE, "box": KIND_BOX, "table": KIND_TABLE}[name]
                put(bi, r_sel[:, 0], r_sel[:, 1], z0_sel, r_sel[:, 2], r_sel[:, 3], z1_sel, active, kd)
                bi += 1

    # -- victims: two body points; partly under a table with prob victim_under_table_prob
    foot = boxes[..., [0, 1, 3, 4]]  # every box footprint (walls, debris, table tops)
    is_table = box_on & (box_kind == KIND_TABLE)
    victims = torch.zeros(k, V, 2, 3, device=d)
    under = torch.zeros(k, V, dtype=torch.bool, device=d)
    mids = torch.zeros(k, V, 2, device=d)
    fail = torch.zeros(k, dtype=torch.long, device=d)
    half_len, clear, m = c.victim_length / 2, c.victim_clear, 0.2
    inner = H - m
    for v in range(V):
        # regular candidates: both points clear of every footprint (tables included)
        mid = _u(-inner + half_len, inner - half_len, (k, K, 2), d)
        th = _u(0.0, math.pi, (k, K), d)
        dv = torch.stack([torch.cos(th), torch.sin(th)], -1) * half_len
        pa, pb = mid + dv, mid - dv
        ok = (~_in_rects(pa, foot, box_on, clear) & ~_in_rects(pb, foot, box_on, clear)
              & ~_near_pillars(pa, pillars, pillar_on, c.pillar_radius + clear)
              & ~_near_pillars(pb, pillars, pillar_on, c.pillar_radius + clear))
        # under-table candidates: point a under a random table near one edge, point b outside that edge
        tw = is_table.float() + 1e-9
        ti = torch.multinomial(tw, K, replacement=True)  # [k, K]
        tr = torch.gather(foot, 1, ti.unsqueeze(-1).expand(-1, -1, 4))  # [k, K, 4]
        edge = torch.randint(0, 4, (k, K), device=d)
        depth = _u(*c.victim_under_depth, (k, K), d)
        along_x = _u(tr[..., 0] + 0.15, tr[..., 2] - 0.15, (k, K), d)
        along_y = _u(tr[..., 1] + 0.15, tr[..., 3] - 0.15, (k, K), d)
        ua = torch.stack([
            torch.where(edge == 2, tr[..., 0] + depth, torch.where(edge == 3, tr[..., 2] - depth, along_x)),
            torch.where(edge == 0, tr[..., 1] + depth, torch.where(edge == 1, tr[..., 3] - depth, along_y)),
        ], -1)
        out = torch.stack([torch.where(edge == 2, -1.0, torch.where(edge == 3, 1.0, 0.0)),
                           torch.where(edge == 0, -1.0, torch.where(edge == 1, 1.0, 0.0))], -1)
        ub = ua + out * c.victim_length
        others = box_on.unsqueeze(1) & (torch.arange(B, device=d).view(1, 1, B) != ti.unsqueeze(-1))  # [k, K, B]
        ub_in = (ub.abs() < inner).all(-1)
        u_ok = (ub_in & ~_in_rects(ub, foot, box_on, clear)
                & ~((ua.unsqueeze(2)[..., 0] > foot.unsqueeze(1)[..., 0] - clear)
                    & (ua.unsqueeze(2)[..., 0] < foot.unsqueeze(1)[..., 2] + clear)
                    & (ua.unsqueeze(2)[..., 1] > foot.unsqueeze(1)[..., 1] - clear)
                    & (ua.unsqueeze(2)[..., 1] < foot.unsqueeze(1)[..., 3] + clear) & others).any(-1)
                & ~_near_pillars(ub, pillars, pillar_on, c.pillar_radius + clear)
                & ~_near_pillars(ua, pillars, pillar_on, c.pillar_radius + clear)
                & is_table.any(-1, keepdim=True))
        umid = (ua + ub) / 2
        want_under = torch.rand(k, device=d) < c.victim_under_table_prob
        cmid = torch.where(want_under.view(k, 1, 1), umid, mid)
        ca = torch.where(want_under.view(k, 1, 1), ua, pa)
        cb = torch.where(want_under.view(k, 1, 1), ub, pb)
        cok = torch.where(want_under.unsqueeze(-1), u_ok, ok)
        # common rules: away from home, apart from earlier victims
        def common(mm):
            far = torch.linalg.norm(mm - home.unsqueeze(1), dim=-1) >= c.victim_min_dist_from_home
            if v:
                sep = torch.linalg.norm(mm.unsqueeze(2) - mids[:, :v].unsqueeze(1), dim=-1).min(-1).values
                far &= sep >= c.victim_min_sep
            return far
        cok = cok & common(cmid)
        ok_reg = ok & common(mid)
        got, (sa, sb, sm) = _pick_first(cok, ca, cb, cmid)
        got_r, (ra, rb, rm) = _pick_first(ok_reg, pa, pb, mid)
        use_u = want_under & got
        sa = torch.where(use_u.unsqueeze(-1), sa, ra)
        sb = torch.where(use_u.unsqueeze(-1), sb, rb)
        sm = torch.where(use_u.unsqueeze(-1), sm, rm)
        fail += (~(use_u | got_r)).long()
        victims[:, v, 0, :2], victims[:, v, 1, :2] = sa, sb
        mids[:, v] = sm
        under[:, v] = use_u
    victims[..., 2] = c.victim_z

    # -- random quarter turn of the whole building (home can be at any wall)
    rot = torch.randint(0, 4, (k,), device=d) if c.rotate_layout else torch.zeros(k, dtype=torch.long, device=d)
    fr = rotate_rects(boxes[..., [0, 1, 3, 4]], rot)
    boxes = torch.stack([fr[..., 0], fr[..., 1], boxes[..., 2], fr[..., 2], fr[..., 3], boxes[..., 5]], -1)
    pillars = rotate_xy(pillars, rot)
    home = rotate_xy(home, rot)
    victims[..., :2] = rotate_xy(victims[..., :2].reshape(k, -1, 2), rot).view(k, V, 2, 2)
    doors = rotate_rects(doors, rot)
    return Layout(boxes, box_on, box_kind, pillars, pillar_on, home, victims, under, doors, door_on, kind,
                  y1, y2, x2, rot, fail)


def take(lay: Layout, idx: torch.Tensor) -> Layout:
    """Layouts idx [m] of a batch (every field is indexed along its first dimension)."""
    return Layout(*[getattr(lay, f)[idx] for f in Layout.__dataclass_fields__])


def room_of(xy: torch.Tensor, lay: Layout) -> torch.Tensor:
    """Room index of env-local points xy [k, M, 2]: 0 = the room with home, then 1, 2 along the route."""
    p = rotate_xy(xy, (4 - lay.rot) % 4)
    x, y = p[..., 0], p[..., 1]
    y1, y2, x2 = lay.y1.unsqueeze(-1), lay.y2.unsqueeze(-1), lay.x2.unsqueeze(-1)
    kind = lay.kind.unsqueeze(-1)
    north = y >= y1
    room = torch.where(north, 1, 0)
    room = torch.where((kind == LAYOUT_ROW) & (y >= y2), 2, room)
    # T: the north room that door 1 opens into is room 1, the other one room 2
    door1_x = ((lay.doors[:, 0, :2] + lay.doors[:, 0, 2:]) / 2)
    door1_x = rotate_xy(door1_x, (4 - lay.rot) % 4)[:, 0:1]
    same_side = (x < x2) == (door1_x < x2)
    room = torch.where((kind == LAYOUT_T) & north & ~same_side, 2, room)
    return room


# ----------------------------------------------------------------------------------------------------------------------
# analytic geometry (vectorised over envs)
# ----------------------------------------------------------------------------------------------------------------------


def _slab(o: torch.Tensor, dvec: torch.Tensor, boxes: torch.Tensor):
    """Ray / segment vs boxes. o, dvec [N, R, 3]; boxes [N, B, 6] -> (t_near, t_far) [N, R, B] in units of dvec."""
    ds = torch.where(dvec.abs() < 1e-9, torch.full_like(dvec, 1e-9), dvec)
    inv = (1.0 / ds).unsqueeze(2)
    oo = o.unsqueeze(2)
    t1 = (boxes[:, None, :, 0:3] - oo) * inv
    t2 = (boxes[:, None, :, 3:6] - oo) * inv
    return torch.minimum(t1, t2).amax(-1), torch.maximum(t1, t2).amin(-1)


def ray_boxes(o: torch.Tensor, dirs: torch.Tensor, boxes: torch.Tensor, on: torch.Tensor, max_range: float) -> torch.Tensor:
    """Distance along unit rays (o, dirs [N, R, 3]) to the first active box, capped at max_range -> [N, R]."""
    tn, tf = _slab(o, dirs, boxes)
    hit = on.unsqueeze(1) & (tf >= tn) & (tf >= 0)
    return torch.where(hit, tn.clamp(min=0.0), torch.full_like(tn, max_range)).amin(-1).clamp(max=max_range)


def ray_pillars(o_xy: torch.Tensor, dirs_xy: torch.Tensor, pillars: torch.Tensor, on: torch.Tensor, radius: float,
                max_range: float) -> torch.Tensor:
    """Horizontal unit rays (o_xy [N, 2], dirs_xy [R, 2]) vs full-height cylinders -> [N, R]."""
    rel = pillars - o_xy.unsqueeze(1)  # [N, P, 2]
    t_ca = torch.einsum("npd,rd->nrp", rel, dirs_xy)
    d2 = (rel**2).sum(-1).unsqueeze(1) - t_ca**2
    hit = on.unsqueeze(1) & (d2 <= radius**2) & (t_ca > 0)
    t_hit = (t_ca - torch.sqrt((radius**2 - d2).clamp(min=0.0))).clamp(min=0.0)
    t_hit = torch.where(hit, t_hit, torch.full_like(t_hit, max_range))
    return t_hit.amin(-1).clamp(max=max_range) if t_hit.shape[-1] else torch.full(t_hit.shape[:2], max_range,
                                                                                  device=o_xy.device)


def segments_blocked(p0: torch.Tensor, p1: torch.Tensor, boxes: torch.Tensor, on: torch.Tensor, pillars: torch.Tensor,
                     p_on: torch.Tensor, radius: float) -> torch.Tensor:
    """Line of sight: is the segment p0 [N, 3] -> p1 [N, M, 3] crossed by an active box or pillar? -> [N, M]."""
    o = p0.unsqueeze(1).expand_as(p1)
    tn, tf = _slab(o, p1 - o, boxes)
    blocked = (on.unsqueeze(1) & (tf >= tn) & (tf > 1e-6) & (tn < 1.0 - 1e-6)).any(-1)
    if pillars.shape[1]:
        a, b = o[..., :2].unsqueeze(2), p1[..., :2].unsqueeze(2)  # [N, M, 1, 2]
        ab = b - a
        q = pillars.unsqueeze(1)  # [N, 1, P, 2]
        tt = (((q - a) * ab).sum(-1) / (ab**2).sum(-1).clamp(min=1e-12)).clamp(0.0, 1.0)
        dist = torch.linalg.norm(a + tt.unsqueeze(-1) * ab - q, dim=-1)
        blocked |= ((dist < radius) & p_on.unsqueeze(1)).any(-1)
    return blocked


def sphere_hits(pos: torch.Tensor, r: float, boxes: torch.Tensor, on: torch.Tensor, pillars: torch.Tensor,
                p_on: torch.Tensor, p_radius: float) -> torch.Tensor:
    """Does a sphere (pos [N, 3], radius r) touch an active box or pillar? -> [N]."""
    q = torch.maximum(torch.minimum(pos.unsqueeze(1), boxes[..., 3:6]), boxes[..., 0:3])
    hit = ((torch.linalg.norm(pos.unsqueeze(1) - q, dim=-1) < r) & on).any(-1)
    if pillars.shape[1]:
        dp = torch.linalg.norm(pillars - pos[:, None, :2], dim=-1)
        hit |= ((dp < p_radius + r) & p_on).any(-1)
    return hit
