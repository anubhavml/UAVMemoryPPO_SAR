"""People lying on the floor for the Blender flight replay, from Blender Studio's CC0 Human Base Meshes bundle
(realistic male / female bodies; unrigged, A-pose).

load_bodies(blend)       -> {"male": obj, "female": obj} (appended, unlinked templates; multires kept)
pose_variant(obj, kind)  -> new mesh with a simple pose made by smooth-weighted joint rotations of the base mesh
                            ("plain", "knee" = one knee raised, "sit" = sitting on the floor with legs forward, "stand" = arms lowered;
                            the meshes face -y; call zone_faces on the template first, the poses keep its zones)
zone_faces(mesh)         -> per-face material index: 0 jacket, 1 trousers, 2 skin, 3 shoes, 4 hair
lying_matrix(H, prone)   -> body-space -> victim-root transform: lying along +x, head at x=+0.72, on the floor
"""

import math

import bpy
import numpy as np
from mathutils import Matrix, Vector

JACKET, PANTS, SKIN, SHOES, HAIR = range(5)


def load_bodies(blend):
    names = {"male": "GEO-body_male_realistic", "female": "GEO-body_female_realistic"}
    with bpy.data.libraries.load(blend, link=False) as (src, dst):
        dst.objects = [n for n in names.values() if n in src.objects]
    out = {}
    for k, n in names.items():
        o = bpy.data.objects.get(n)
        if o is None:
            continue
        for m in list(o.modifiers):  # base mesh only (no sculpted detail), smoothed by subdivision
            o.modifiers.remove(m)
        sub = o.modifiers.new("sub", "SUBSURF")
        sub.levels, sub.render_levels = 1, 2
        o.data.materials.clear()
        out[k] = o
    return out


def _verts(me):
    v = np.empty(len(me.vertices) * 3, np.float64)
    me.vertices.foreach_get("co", v)
    return v.reshape(-1, 3)


def _landmarks(V):
    H = V[:, 2].max()
    lm = {"H": H}
    for side in (1, -1):
        s = V[:, 0] * side
        # leg centre lines from cross-sections (legs only: below the crotch, this side of the midline)
        for name, zf in (("knee", 0.285), ("hip", 0.47)):
            band = (np.abs(V[:, 2] - zf * H) < 0.015 * H) & (s > 0.01) & (s < 0.16 * H / 1.69 + 0.1)
            c = V[band].mean(0)
            lm[(name, side)] = c
        tip = V[np.argmax(s)]
        sh = np.array([side * 0.105 * H, 0.0, 0.818 * H])
        lm[("hand_tip", side)] = tip
        lm[("shoulder", side)] = sh
    lm[("hip", 1)][2] = lm[("hip", -1)][2] = 0.53 * H  # hip joint sits above the crotch cross-section
    return lm


def _smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _rot(V, w, pivot, axis, ang):
    """Rotate vertices about an axis through pivot by ang * w (per-vertex weight)."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    out = V.copy()
    sel = w > 1e-4
    p = V[sel] - pivot
    a = ang * w[sel][:, None]
    c, s = np.cos(a), np.sin(a)
    k = axis[None, :]
    out[sel] = pivot + p * c + np.cross(k, p) * s + k * (p @ axis)[:, None] * (1 - c)
    return out


def pose_variant(obj, kind, side=1):
    me = obj.data.copy()
    me.name = f"{obj.name}_{kind}_{side}"
    if kind == "plain":
        return me
    V = _verts(me)
    lm = _landmarks(V)
    H = lm["H"]
    s = V[:, 0] * side
    if kind == "knee":  # hip flexion 40 deg, knee flexion 75 deg (front of the body is -y)
        leg = s > 0.012 * H
        hip, knee = lm[("hip", side)], lm[("knee", side)]
        w_hip = _smooth(-V[:, 2], -(hip[2] - 0.03 * H), -(hip[2] - 0.12 * H)) * leg
        w_knee = _smooth(-V[:, 2], -(knee[2] + 0.02 * H), -(knee[2] - 0.03 * H)) * leg
        V = _rot(V, w_knee, knee, (1, 0, 0), math.radians(75))
        V = _rot(V, w_hip, hip, (1, 0, 0), math.radians(-40))
    elif kind in ("sit", "stand"):
        # arms lowered from the A-pose (adduction about the front-back axis through the shoulder)
        for sd in (1, -1):
            sh, tip = lm[("shoulder", sd)], lm[("hand_tip", sd)]
            d = (tip - sh) / np.linalg.norm(tip - sh)
            t = (V - sh) @ d
            w = _smooth(t, 0.0, 0.09 * H) * (V[:, 0] * sd > 0.115 * H)
            V = _rot(V, w, sh, (0, 1, 0), math.radians((12 if kind == "stand" else 0) * sd))
        if kind == "sit":  # sitting on the floor, legs forward: both hips flexed 90 deg, one knee a little bent
            hipz = 0.53 * H
            leg = np.abs(V[:, 0]) < 0.16 * H
            w = _smooth(-V[:, 2], -(hipz - 0.02 * H), -(hipz - 0.11 * H)) * leg
            knee = lm[("knee", side)]
            wk = _smooth(-V[:, 2], -(knee[2] + 0.02 * H), -(knee[2] - 0.03 * H)) * (s > 0.012 * H)
            V = _rot(V, wk, knee, (1, 0, 0), math.radians(35))
            V = _rot(V, w, np.array([0.0, 0.0, hipz]), (1, 0, 0), math.radians(-88))
    me.vertices.foreach_set("co", V.ravel())
    me.update()
    return me


def zone_faces(me):
    V = _verts(me)
    lm = _landmarks(V)
    H = lm["H"]
    n = len(me.polygons)
    c = np.empty(n * 3)
    me.polygons.foreach_get("center", c)
    C = c.reshape(-1, 3)
    z, ax, y = C[:, 2] / H, np.abs(C[:, 0]) / H, C[:, 1] / H
    idx = np.full(n, PANTS, np.int32)
    idx[z >= 0.575] = JACKET
    idx[z < 0.045] = SHOES
    idx[z >= 0.83] = SKIN  # neck and head
    idx[(z >= 0.962) | ((z >= 0.875) & (y > 0.004))] = HAIR  # crown and back of the head; the face stays skin
    # arms: sleeves down to the wrist, then skin (hands); measured along the A-pose arm
    for side in (1, -1):
        sh, tip = lm[("shoulder", side)], lm[("hand_tip", side)]
        L = np.linalg.norm(tip - sh)
        d = (tip - sh) / L
        t = (C - sh) @ d
        r = np.linalg.norm((C - sh) - t[:, None] * d[None], axis=1)
        arm = (C[:, 0] * side > 0.09 * H) & (t > 0.02 * H) & (r < 0.06 * H) & (z < 0.85)
        idx[arm] = JACKET
        idx[arm & (t > L - 0.115 * H)] = SKIN
    me.polygons.foreach_set("material_index", idx)
    me.update()
    return idx


def lying_matrix(V_mesh, prone=False, head_at=0.72):
    """Map body space (standing, front -y, feet z=0) to lying along +x with the head at x=head_at, on z=0."""
    H = V_mesh[:, 2].max()
    # these meshes face -y
    if prone:  # face down: front (-y) to -z, head to -y
        R = Matrix.Rotation(math.radians(90), 4, "X")
    else:  # face up: front (-y) to +z, head to +y
        R = Matrix.Rotation(math.radians(-90), 4, "X")
    Rz = Matrix.Rotation(math.radians(90 if prone else -90), 4, "Z")  # head to +x
    M = Rz @ R
    P = np.array([(M @ Vector(v)).to_tuple() for v in V_mesh[:: max(1, len(V_mesh) // 4000)]])
    lift = -P[:, 2].min()
    shift = head_at - P[:, 0].max()
    cy = -(P[:, 1].max() + P[:, 1].min()) / 2
    return Matrix.Translation((shift, cy, lift)) @ M


def upright_matrix(V_mesh):
    """Sitting/standing: body space -> root (facing +x), lowest point on z=0, hips over the origin."""
    M = Matrix.Rotation(math.radians(-90), 4, "Z")  # front (-y) to +x
    P = np.array([(M @ Vector(v)).to_tuple() for v in V_mesh[:: max(1, len(V_mesh) // 4000)]])
    return Matrix.Translation((0.0, 0.0, -P[:, 2].min())) @ M


def clothe(me):
    """Turn the zones into loose clothes: Laplacian-smooth the jacket (torso) and trouser (hip) regions so the anatomy
    under them disappears, then push them out a little along the normals. Call after zone_faces, before posing."""
    V = _verts(me)
    H = V[:, 2].max()
    nv = len(V)
    fi = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("material_index", fi)
    vz = np.full(nv, -1, np.int32)
    for f, m in zip(me.polygons, fi):
        for v in f.vertices:
            if m in (JACKET, PANTS):
                vz[v] = max(vz[v], m == JACKET)  # 1 jacket, 0 trousers
            elif m == SKIN:
                vz[v] = -2  # keep skin borders fixed
    E = np.empty(len(me.edges) * 2, np.int32)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    deg = np.bincount(E.ravel(), minlength=nv).astype(float)
    torso = (vz == 1) & (V[:, 2] > 0.57 * H) & (V[:, 2] < 0.83 * H) & (np.abs(V[:, 0]) < 0.12 * H)
    hips = (vz == 0) & (V[:, 2] > 0.42 * H) & (V[:, 2] < 0.6 * H)
    for mask, iters in ((torso, 30), (hips, 12)):
        for _ in range(iters):
            acc = np.zeros_like(V)
            np.add.at(acc, E[:, 0], V[E[:, 1]])
            np.add.at(acc, E[:, 1], V[E[:, 0]])
            avg = acc / np.maximum(deg, 1)[:, None]
            V[mask] += 0.5 * (avg[mask] - V[mask])
    me.vertices.foreach_set("co", V.ravel())
    me.update()
    N = np.empty(nv * 3)
    me.vertices.foreach_get("normal", N)
    N = N.reshape(-1, 3)
    off = np.where(vz == 1, 0.014, np.where(vz == 0, 0.007, 0.0))
    V += N * off[:, None]
    me.vertices.foreach_set("co", V.ravel())
    me.update()

