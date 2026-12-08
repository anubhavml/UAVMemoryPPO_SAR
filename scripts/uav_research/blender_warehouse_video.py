"""Blender (Cycles) replay of one exported flight in a damaged-warehouse setting (v2 of blender_flight_video.py).

Same flight data, Crazyflie mesh, timing and camera plan as blender_flight_video.py; the scene is dressed as a
partly collapsed warehouse with scanned CC0 assets from Poly Haven (fetched by ~/blender/assets/fetch_polyhaven.py):
worn concrete floor with rubble patches, concrete/corrugated-iron walls with a band of open windows and a door,
steel roof girders with a collapsed roof section, rubble piles, fallen sheets, shelving, barrels, crates and a small
rescue staging area. Lighting: HDRI sky (its sun clamped) + a matching sun lamp through the windows and roof opening,
light dust in the air (volumetric) so the light shafts show, two portable work lights.

Visual encoding (kept light):
  camera footprint  -> a cool spot light from the vehicle, half-angle 35 deg (as in the sim); off during dropout
  victims           -> thin floor ring: red = not yet confirmed, white flash = counted detection, green = confirmed
  GPS position fix  -> thin yellow ring expanding from the vehicle
  flown path        -> thin cyan line, faded near the camera
Victims are drawn as people (Blender Studio CC0 Human Base Meshes; lying, sitting or standing) for readability; in
the simulation they are points; positions are exact.

    blender -b -P scripts/uav_research/blender_warehouse_video.py -- --flight <npz> --out <dir>
        [--still F ...] [--frames A B] [--samples 128] [--res 1920 1080] [--no_render]
"""

import argparse
import glob
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--flight", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--crazyflie", default=os.path.expanduser(
    "~/miniconda3/envs/env_isaaclab/lib/python3.11/site-packages/isaacsim/extscache/omni.warp.core-1.8.2+lx64/"
    "warp/examples/assets/crazyflie.usd"))
ap.add_argument("--assets", default=os.path.expanduser("~/blender/assets/polyhaven"))
ap.add_argument("--humans", default=os.path.expanduser(
    "~/blender/assets/human_base_meshes/human-base-meshes-bundle-v1.4.1/human_base_meshes_bundle.blend"))
ap.add_argument("--frames", type=int, nargs=2, default=None)
ap.add_argument("--still", type=int, nargs="*", default=None)
ap.add_argument("--samples", type=int, default=128)
ap.add_argument("--res", type=int, nargs=2, default=[1920, 1080])
ap.add_argument("--exposure", type=float, default=1.0)
ap.add_argument("--fog", type=float, default=0.03, help="dust density (1/m)")
ap.add_argument("--no_render", action="store_true")
args = ap.parse_args(argv)

FPS = 30
INTRO_S, OUTRO_S = 3.0, 4.5
D = np.load(args.flight, allow_pickle=True)
DT = float(D["step_dt"])
POS, QUAT, RFP = D["pos"].astype(float), D["quat"].astype(float), D["r_fp"].astype(float)
FOUND, DETC, FIX, DROP = D["found"], D["det_count"], D["fix"].copy(), D["dropout"]
FIX[0] = True  # the first fix is delivered with the reset observation
VICT, PIL = D["victims"].astype(float), D["pillars"].astype(float)
A, CEIL, RPIL = float(D["area"]), float(D["ceiling"]), float(D["obstacle_radius"])
FOV = float(D["fov_deg"])
NS = len(POS)
HOME = POS[0].copy()  # the vehicle starts above its home pad
T_END = (NS - 1) * DT
F_INTRO, F_FLIGHT = int(INTRO_S * FPS), int(round(T_END * FPS))
F_TOTAL = F_INTRO + F_FLIGHT + int(OUTRO_S * FPS)
h = A / 2

# building (interior faces) and roof heights
K = A / 12.0  # layout scale (the scene was laid out for the 12 m arena)
BX, BY = h + 5.5, h + 6.5
WIN0, WIN1, EAVE = 4.4, 6.4, 8.6
GIRDER_Z = 8.0
DOOR = (-1.5, 3.0, 4.2)  # north wall opening: x0, x1, height


def sim_t(f):  # simulation time (s) shown at frame f (1-based frames)
    return float(np.clip((f - 1 - F_INTRO) / FPS, 0.0, T_END))


def at(arr, t):  # linear interpolation of a per-step array at time t
    x = t / DT
    i = int(np.clip(math.floor(x), 0, NS - 1))
    j = min(i + 1, NS - 1)
    w = x - i
    return arr[i] * (1 - w) + arr[j] * w


def quat_at(t):
    x = t / DT
    i = int(np.clip(math.floor(x), 0, NS - 1))
    j = min(i + 1, NS - 1)
    return Quaternion(QUAT[i]).slerp(Quaternion(QUAT[j]), x - i)


def step_of(t):
    return int(np.clip(round(t / DT), 0, NS - 1))


def gsmooth(x, sigma_s):
    n = int(3 * sigma_s / DT) + 1
    k = np.exp(-0.5 * (np.arange(-n, n + 1) * DT / sigma_s) ** 2)
    k /= k.sum()
    x = np.asarray(x, float).reshape(len(x), -1)
    return np.stack([np.convolve(np.pad(x[:, i], n, mode="edge"), k, mode="valid") for i in range(x.shape[1])], 1)


SMOOTH = gsmooth(POS, 0.6)
FAST = gsmooth(POS, 0.12)

# ------------------------------------------------------------------ helpers
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = FPS
sc.frame_start, sc.frame_end = 1, F_TOTAL
rng = np.random.default_rng(11)


def mat(name, color=(0.8, 0.8, 0.8), rough=0.5, metal=0.0, emit=None, strength=0.0, alpha=1.0, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    b.inputs["Coat Weight"].default_value = coat
    if emit is not None:
        b.inputs["Emission Color"].default_value = (*emit, 1)
        b.inputs["Emission Strength"].default_value = strength
    b.inputs["Alpha"].default_value = alpha
    return m


def glow_mat(name, color, strength, alpha, fade=None):
    """Emission mixed with transparency; 'em' colour/strength and the opacity are animatable (opacity: the 'mix'
    factor, or with fade=(near, far) the Value node 'alpha', faded out within near..far metres of the camera)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.name = "em"
    em.inputs["Color"].default_value = (*color, 1)
    em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.name = "mix"
    mix.inputs[0].default_value = alpha
    if fade is not None:
        av = nt.nodes.new("ShaderNodeValue"); av.name = "alpha"; av.outputs[0].default_value = alpha
        cd_ = nt.nodes.new("ShaderNodeCameraData")
        mr_ = nt.nodes.new("ShaderNodeMapRange")
        mr_.inputs["From Min"].default_value, mr_.inputs["From Max"].default_value = fade
        nt.links.new(cd_.outputs["View Distance"], mr_.inputs["Value"])
        mu_ = nt.nodes.new("ShaderNodeMath"); mu_.operation = "MULTIPLY"
        nt.links.new(av.outputs[0], mu_.inputs[0]); nt.links.new(mr_.outputs["Result"], mu_.inputs[1])
        nt.links.new(mu_.outputs[0], mix.inputs[0])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    return m


def tex_file(asset, key):
    f = glob.glob(os.path.join(args.assets, "textures", asset, f"{asset}_{key}_2k.*"))
    return f[0] if f else None


def pbr(name, asset, tile=2.0, tint=(1, 1, 1), rough_add=0.0, bump=0.35, coords="Object", ao=True):
    """Scanned PBR material, box-projected (tile = metres per texture repeat). Returns (material, nodes dict)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1 / tile, 1 / tile, 1 / tile)
    nt.links.new(tc.outputs[coords], mp.inputs["Vector"])

    def img(key, color=True):
        p = tex_file(asset, key)
        if p is None:
            return None
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(p, check_existing=True)
        if not color:
            n.image.colorspace_settings.name = "Non-Color"
        n.projection = "BOX"
        n.projection_blend = 0.25
        nt.links.new(mp.outputs[0], n.inputs["Vector"])
        return n

    dif, rgh, dsp, aoi = img("diff"), img("rough", False), img("disp", False), img("ao", False) if ao else None
    col = dif.outputs["Color"]
    tn = nt.nodes.new("ShaderNodeMix")
    tn.data_type = "RGBA"
    tn.blend_type = "MULTIPLY"
    tn.inputs["Factor"].default_value = 1.0
    nt.links.new(col, tn.inputs[6])
    tn.inputs[7].default_value = (*tint, 1)
    col = tn.outputs[2]
    if aoi is not None:
        am = nt.nodes.new("ShaderNodeMix")
        am.data_type = "RGBA"
        am.blend_type = "MULTIPLY"
        am.inputs["Factor"].default_value = 0.8
        nt.links.new(col, am.inputs[6])
        nt.links.new(aoi.outputs["Color"], am.inputs[7])
        col = am.outputs[2]
    nt.links.new(col, b.inputs["Base Color"])
    if rgh is not None:
        ad = nt.nodes.new("ShaderNodeMath")
        ad.operation = "ADD"
        ad.use_clamp = True
        ad.inputs[1].default_value = rough_add
        nt.links.new(rgh.outputs["Color"], ad.inputs[0])
        nt.links.new(ad.outputs[0], b.inputs["Roughness"])
    if dsp is not None and bump > 0:
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        bp.inputs["Distance"].default_value = 0.02
        nt.links.new(dsp.outputs["Color"], bp.inputs["Height"])
        nt.links.new(bp.outputs[0], b.inputs["Normal"])
    return m, dict(nt=nt, bsdf=b, col=col, mp=mp, tc=tc)


def link(o):
    bpy.context.collection.objects.link(o)
    return o


def mesh_obj(name, verts, faces, m=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    o = link(bpy.data.objects.new(name, me))
    if m:
        o.data.materials.append(m)
    return o


def prim(op, name, m=None, smooth=True, **kw):
    getattr(bpy.ops.mesh, op)(**kw)
    o = bpy.context.active_object
    o.name = name
    if m:
        o.data.materials.append(m)
    if smooth:
        bpy.ops.object.shade_smooth()
    return o


BOX_F = [(3, 2, 1, 0), (5, 6, 7, 4), (1, 5, 4, 0), (2, 6, 5, 1), (3, 7, 6, 2), (0, 4, 7, 3)]  # outward normals


def box(name, c, s, m, yaw=0.0, world=True):
    """Axis box of size s centred at c (rotated by yaw about z). world=True bakes the transform into the mesh
    (so world-space texture coordinates line up across walls)."""
    hx, hy, hz = s[0] / 2, s[1] / 2, s[2] / 2
    v = [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, hy, -hz), (-hx, hy, -hz),
         (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz)]
    R = Matrix.Rotation(yaw, 3, "Z")
    if world:
        v = [tuple(Vector(c) + R @ Vector(p)) for p in v]
        return mesh_obj(name, v, BOX_F, m)
    o = mesh_obj(name, v, BOX_F, m)
    o.location, o.rotation_euler = c, (0, 0, yaw)
    return o


# ------------------------------------------------------------------ world: HDRI sky with its sun clamped + sun lamp
hdr_path = glob.glob(os.path.join(args.assets, "hdri", "*.hdr"))[0]
hdr = bpy.data.images.load(hdr_path)
W_, H_ = hdr.size
px = np.empty(W_ * H_ * 4, np.float32)
hdr.pixels.foreach_get(px)
lum = px.reshape(H_, W_, 4)[..., :3] @ np.array([0.2126, 0.7152, 0.0722], np.float32)
iy, ix = np.unravel_index(np.argmax(lum), lum.shape)
del px, lum
u_, v_ = (ix + 0.5) / W_, (iy + 0.5) / H_
HDRI_EL = (v_ - 0.5) * math.pi
SUN_EL = math.radians(58)  # sun lamp; the HDRI's own sun is clamped below, so the lamp sets the shafts
az_img = math.atan2(math.sin((u_ - 0.5) * 2 * math.pi), -math.cos((u_ - 0.5) * 2 * math.pi))
SUN_AZ = math.radians(52)  # sun from the north-east: back light for the main (south-west) views
theta = az_img - SUN_AZ
w = bpy.data.worlds.new("sky")
sc.world = w
w.use_nodes = True
nt = w.node_tree
tc = nt.nodes.new("ShaderNodeTexCoord")
mp = nt.nodes.new("ShaderNodeMapping")
mp.inputs["Rotation"].default_value = (0, 0, theta)
nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
env = nt.nodes.new("ShaderNodeTexEnvironment")
env.image = hdr
nt.links.new(mp.outputs[0], env.inputs["Vector"])
clamp = nt.nodes.new("ShaderNodeVectorMath")
clamp.operation = "MINIMUM"
clamp.inputs[1].default_value = (4.0, 4.0, 4.0)
nt.links.new(env.outputs["Color"], clamp.inputs[0])
bg = nt.nodes["Background"]
bg.inputs["Strength"].default_value = 1.3
nt.links.new(clamp.outputs[0], bg.inputs["Color"])
sun_dir = Vector((math.cos(SUN_EL) * math.cos(SUN_AZ), math.cos(SUN_EL) * math.sin(SUN_AZ), math.sin(SUN_EL)))
sun = link(bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")))
sun.data.energy = 9.0
sun.data.angle = math.radians(0.8)
sun.data.color = (1.0, 0.9, 0.78)
sun.rotation_mode = "QUATERNION"
sun.rotation_quaternion = sun_dir.to_track_quat("Z", "Y")
print(f"[sky] hdri sun elevation {math.degrees(HDRI_EL):.1f} deg, lamp {math.degrees(SUN_EL):.0f} deg, hdri rotation {math.degrees(theta):.1f} deg", flush=True)

# ------------------------------------------------------------------ materials
floor_m, fn = pbr("floor", "concrete_floor_worn_001", tile=3.0, tint=(0.85, 0.83, 0.8), bump=0.3, coords="Object")
# patches of rubble / dirty concrete blended in with a large noise mask
nt = fn["nt"]
for asset, tile, scale, lo, hi in (("dirty_concrete", 4.0, 0.09, 0.48, 0.62), ("rubble", 2.5, 0.16, 0.6, 0.7)):
    mpp = nt.nodes.new("ShaderNodeMapping")
    mpp.inputs["Scale"].default_value = (1 / tile,) * 3
    nt.links.new(fn["tc"].outputs["Object"], mpp.inputs["Vector"])
    im = nt.nodes.new("ShaderNodeTexImage")
    im.image = bpy.data.images.load(tex_file(asset, "diff"), check_existing=True)
    im.projection = "BOX"
    nt.links.new(mpp.outputs[0], im.inputs["Vector"])
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale * 10
    nz.inputs["Detail"].default_value = 6.0
    nt.links.new(fn["tc"].outputs["Object"], nz.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = lo, hi
    nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
    mx = nt.nodes.new("ShaderNodeMix")
    mx.data_type = "RGBA"
    nt.links.new(mr.outputs["Result"], mx.inputs["Factor"])
    nt.links.new(fn["col"], mx.inputs[6])
    nt.links.new(im.outputs["Color"], mx.inputs[7])
    fn["col"] = mx.outputs[2]
nt.links.new(fn["col"], fn["bsdf"].inputs["Base Color"])

wall_m, _ = pbr("wall", "concrete_wall_006", tile=3.0, tint=(0.8, 0.78, 0.74))
brick_m, _ = pbr("brick", "factory_brick", tile=2.5, tint=(0.75, 0.7, 0.66))
iron_m, _ = pbr("iron", "rusty_corrugated_iron", tile=2.0, tint=(0.8, 0.8, 0.8), bump=0.6)
steel_m, _ = pbr("steel", "rusty_metal_02", tile=1.5, tint=(0.55, 0.52, 0.5), bump=0.2)
col_m, _ = pbr("column", "rough_concrete", tile=1.5, tint=(0.78, 0.76, 0.72))
debris_m, _ = pbr("debris", "concrete_debris", tile=0.3, tint=(0.8, 0.78, 0.75), bump=0.8)
ground_m, _ = pbr("outside", "dirty_concrete", tile=5.0, tint=(0.8, 0.78, 0.72), coords="Object")

# ------------------------------------------------------------------ building shell
FL = 14.0
mesh_obj("floor", [(-BX, -BY, 0), (BX, -BY, 0), (BX, BY, 0), (-BX, BY, 0)], [(0, 1, 2, 3)], floor_m)
G = 150
mesh_obj("outside", [(-G, -G, -0.02), (G, -G, -0.02), (G, G, -0.02), (-G, G, -0.02)], [(0, 1, 2, 3)], ground_m)
T = 0.3  # wall thickness


def wall_run(axis, const, a0, a1, sign):
    """One wall: solid lower part, window band with piers and mullions, corrugated iron upper part.
    axis 'x': wall along x at y=const; 'y': along y at x=const. sign: outward direction."""
    def B(name, lo, hi, z0, z1, m, inset=0.0):
        c_ = (lo + hi) / 2
        L = hi - lo
        off = const + sign * (T / 2 + inset)
        if axis == "x":
            return box(name, (c_, off, (z0 + z1) / 2), (L, T, z1 - z0), m)
        return box(name, (off, c_, (z0 + z1) / 2), (T, L, z1 - z0), m)
    # lower (with the door gap on the north wall)
    if axis == "x" and const > 0:
        B("wall_lo", a0, DOOR[0], 0, WIN0, wall_m)
        B("wall_lo", DOOR[1], a1, 0, WIN0, wall_m)
        B("door_lintel", DOOR[0], DOOR[1], DOOR[2], WIN0, wall_m)
        # half-open roller shutter
        B("shutter", DOOR[0] + 0.05, DOOR[1] - 0.05, DOOR[2] - 1.1, DOOR[2], iron_m, inset=0.1)
    else:
        B("wall_lo", a0, a1, 0, WIN0, wall_m)
    B("wall_hi", a0, a1, WIN1, EAVE + 0.2, iron_m)
    # window band: piers every 3 m, steel frames in the openings (some broken / missing)
    n = int(round((a1 - a0) / 3.0))
    step = (a1 - a0) / n
    for k in range(n + 1):
        x_ = a0 + k * step
        B("pier", x_ - 0.25, x_ + 0.25, WIN0, WIN1, brick_m)
        if k < n and rng.random() > 0.2:
            lo, hi = x_ + 0.25, x_ + step - 0.25
            for q in (1 / 3, 2 / 3):
                xm = lo + q * (hi - lo)
                B("mullion", xm - 0.03, xm + 0.03, WIN0, WIN1, steel_m, inset=-0.05)
            B("transom", lo, hi, (WIN0 + WIN1) / 2 - 0.03, (WIN0 + WIN1) / 2 + 0.03, steel_m, inset=-0.05)
    B("sill", a0, a1, WIN0 - 0.05, WIN0 + 0.04, steel_m, inset=-0.12)


wall_run("x", -BY, -BX - T, BX + T, -1)
wall_run("x", BY, -BX - T, BX + T, 1)
wall_run("y", -BX, -BY, BY, -1)
wall_run("y", BX, -BY, BY, 1)

# girders (I-beams along x) and purlins; pillars up to the girders
GIRDERS_Y = list(np.arange(-BY + 2.5, BY - 1.0, 4.0))
for gy in GIRDERS_Y:
    box("girder_w", (0, gy, GIRDER_Z + 0.2), (2 * BX, 0.02, 0.4), steel_m)
    for dz in (0.0, 0.4):
        box("girder_f", (0, gy, GIRDER_Z + dz), (2 * BX, 0.2, 0.025), steel_m)
for px_ in np.arange(-BX + 1.5, BX, 3.0):
    box("purlin", (px_, 0, GIRDER_Z + 0.5), (0.12, 2 * BY, 0.18), steel_m)
for i, (x, y) in enumerate(PIL):
    o = prim("primitive_cylinder_add", f"pillar{i}", col_m, vertices=64, radius=RPIL, depth=GIRDER_Z,
             location=(x, y, GIRDER_Z / 2))
    bv = o.modifiers.new("bevel", "BEVEL"); bv.width = 0.02; bv.segments = 2; bv.limit_method = "ANGLE"
    box(f"cap{i}", (x, y, GIRDER_Z - 0.1), (0.75, 0.75, 0.12), steel_m)
    gy = min(GIRDERS_Y, key=lambda g: abs(g - y))  # tie beam from the column head to the nearest girder
    box(f"tie{i}", (x, (y + gy) / 2, GIRDER_Z + 0.05), (0.16, abs(gy - y) + 0.3, 0.2), steel_m)

# roof: corrugated sheets; a collapsed section over the arena lets the sun in
ROOF, PANEL = [], (2.0, 1.5)
LAND = np.array([0.6, -0.4])  # where the shaft through the opening reaches the floor
hole_c = LAND + EAVE / math.tan(SUN_EL) * np.array([math.cos(SUN_AZ), math.sin(SUN_AZ)])
nz_ph = rng.uniform(0, 6.28, 3)


def hole_r(ang):
    return K * (4.6 + 0.8 * math.sin(3 * ang + nz_ph[0]) + 0.5 * math.sin(5 * ang + nz_ph[1]))


sheet_me = bpy.data.meshes.new("sheet")
sheet_me.from_pydata([(-1, -0.75, 0), (1, -0.75, 0), (1, 0.75, 0), (-1, 0.75, 0)], [], [(0, 1, 2, 3)])
sheet_me.materials.append(iron_m)
for ix_ in range(int(2 * BX / PANEL[0]) + 1):
    for iy_ in range(int(2 * BY / PANEL[1]) + 1):
        cx = -BX + PANEL[0] * (ix_ + 0.5)
        cy = -BY + PANEL[1] * (iy_ + 0.5)
        if abs(cx) > BX + 0.3 or abs(cy) > BY + 0.3:
            continue
        d_ = np.array([cx, cy]) - hole_c
        r_ = np.linalg.norm(d_)
        R_ = hole_r(math.atan2(d_[1], d_[0]))
        if r_ < R_ - 1.0 or rng.random() < 0.09:
            continue  # gone (the main opening, plus a few scattered missing sheets)
        o = link(bpy.data.objects.new("roof", sheet_me))
        o.location = (cx, cy, EAVE)
        if r_ < R_ + 0.4:  # torn edge: some sheets hang down into the hall
            o.rotation_euler = (rng.uniform(-0.9, 0.9) * (rng.random() < 0.6), rng.uniform(-0.35, 0.35), 0)
            o.location = (cx, cy, EAVE - 0.4)
        ROOF.append(o)

# ------------------------------------------------------------------ props (Poly Haven glTF), instanced
LIB = {}


def lib(name, keep=None):
    if name in LIB:
        return LIB[name]
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=glob.glob(os.path.join(args.assets, "models", name, "*.gltf"))[0])
    new = [o for o in bpy.data.objects if o not in before]
    parts = [o for o in new if o.type == "MESH" and (keep is None or keep(o.name))]
    pts = [o.matrix_world @ Vector(c) for o in parts for c in o.bound_box]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    off = Matrix.Translation((-(mn.x + mx.x) / 2, -(mn.y + mx.y) / 2, -mn.z))
    LIB[name] = ([(o.data, off @ o.matrix_world) for o in parts], mx - mn)
    for o in new:
        bpy.data.objects.remove(o, do_unlink=True)
    return LIB[name]


PLACED = []  # (x, y, radius, height) of placed props, for spacing checks


def place(name, x, y, yaw=0.0, s=1.0, z=0.0, tilt=(0.0, 0.0), keep=None):
    parts, size = lib(name, keep)
    root = link(bpy.data.objects.new(name, None))
    root.location = (x, y, z)
    root.rotation_euler = (tilt[0], tilt[1], yaw)
    root.scale = (s, s, s)
    for me, mw in parts:
        o = link(bpy.data.objects.new(name + "_p", me))
        o.parent = root
        o.matrix_parent_inverse = Matrix.Identity(4)
        o.matrix_basis = mw
    PLACED.append((x, y, 0.5 * s * max(size.x, size.y), s * size.z))
    return root


def path_clear(x, y, r, hgt):
    d = np.hypot(POS[:, 0] - x, POS[:, 1] - y)
    near = d < r + 0.6
    return (not near.any()) or (POS[near, 2].min() > hgt + 0.6)


def free(x, y, r, hgt, vic=1.0, others=True):
    if np.hypot(*(VICT - [x, y]).T).min() < vic + r:
        return False
    if np.hypot(*(PIL - [x, y]).T).min() < RPIL + r + 0.15:
        return False
    if np.hypot(x - HOME[0], y - HOME[1]) < 1.3 + r:
        return False
    if others and any(np.hypot(x - a, y - b) < 0.85 * (r + c) for a, b, c, _ in PLACED):
        return False
    return path_clear(x, y, r, hgt)


def scatter(name, n, region, s=(1.0, 1.0), tries=400, flat=None, vic=1.0, z=0.0, tilt=None):
    parts, size = lib(name)
    k = 0
    for _ in range(tries):
        if k >= n:
            break
        x, y = rng.uniform(region[0], region[1]), rng.uniform(region[2], region[3])
        sc_ = rng.uniform(*s)
        r = 0.5 * sc_ * max(size.x, size.y)
        if not free(x, y, r, sc_ * size.z, vic=vic):
            continue
        t = tilt() if tilt else (0.0, 0.0)
        place(name, x, y, rng.uniform(0, 2 * math.pi), sc_, z, t)
        k += 1
    return k


# rubble piles (concrete chunks) under the roof opening and along the walls
stones = [n for n in ("namaqualand_stones_01", "rock_07")]
PILES = [(K * x, K * y, r, hh) for x, y, r, hh in
         ((2.4, 1.9, 1.1, 0.7), (-3.7, 3.4, 0.9, 0.5), (-3.6, -5.6, 0.8, 0.45), (2.3, -4.2, 0.7, 0.35),
          (-9.5, 9.5, 1.3, 0.9), (9.6, -10.0, 1.2, 0.8), (9.8, 4.0, 1.0, 0.6))]
chunk_me = []  # each stone re-centred on its own base, so scaling it does not move it
for nm in stones:
    for me, mw in lib(nm)[0]:
        pts = [mw @ Vector(c) for c in [v.co for v in me.vertices]]
        cx_ = sum(p.x for p in pts) / len(pts); cy_ = sum(p.y for p in pts) / len(pts)
        chunk_me.append((me, Matrix.Translation((-cx_, -cy_, -min(p.z for p in pts))) @ mw))


def as_concrete(o):  # half of the chunks get the broken-concrete material instead of the rock scan
    if rng.random() < 0.6:
        o.material_slots[0].link = "OBJECT"
        o.material_slots[0].material = debris_m
    return o

for (px_, py_, pr, ph) in PILES:
    if not free(px_, py_, pr, ph, vic=0.9, others=False):
        print(f"[props] pile at ({px_}, {py_}) skipped", flush=True)
        continue
    PLACED.append((px_, py_, pr, ph))
    for _ in range(int(90 * pr * pr)):
        a_, r_ = rng.uniform(0, 2 * math.pi), pr * math.sqrt(rng.random())
        x, y = px_ + r_ * math.cos(a_), py_ + r_ * math.sin(a_)
        zz = ph * (1 - (r_ / pr) ** 2) * rng.uniform(0.6, 1.0)
        me, mw = chunk_me[rng.integers(len(chunk_me))]
        o = link(bpy.data.objects.new("chunk", me))
        s_ = rng.uniform(2.5, 6.0)
        o.matrix_world = (Matrix.Translation((x, y, zz)) @ Euler(rng.uniform(0, 6.28, 3)).to_matrix().to_4x4()
                          @ Matrix.Diagonal((s_, s_, s_, 1)) @ mw)
        as_concrete(o)
# loose chunks scattered over the floor (small, so they can be anywhere except on top of a person)
for _ in range(220):
    x, y = rng.uniform(-BX + 0.5, BX - 0.5), rng.uniform(-BY + 0.5, BY - 0.5)
    if np.hypot(*(VICT - [x, y]).T).min() < 0.55 or np.hypot(*(PIL - [x, y]).T).min() < RPIL + 0.1:
        continue
    if np.hypot(x - HOME[0], y - HOME[1]) < 0.7:
        continue
    me, mw = chunk_me[rng.integers(len(chunk_me))]
    o = link(bpy.data.objects.new("chunk", me))
    s_ = rng.uniform(1.0, 3.0)
    o.matrix_world = (Matrix.Translation((x, y, 0)) @ Matrix.Rotation(rng.uniform(0, 6.28), 4, "Z")
                      @ Matrix.Diagonal((s_, s_, s_, 1)) @ mw)
    as_concrete(o)

# fallen roof sheets (bent) and a fallen girder
for _ in range(60):
    if sum(1 for o in bpy.data.objects if o.name.startswith("fallen_sheet")) >= 7:
        break
    x, y = rng.uniform(-h + 0.5, h - 0.5), rng.uniform(-h + 0.5, h - 0.5)
    if not free(x, y, 1.0, 0.5, vic=0.8):
        continue
    o = link(bpy.data.objects.new("fallen_sheet", sheet_me))
    o.location = (x, y, 0.12)
    o.rotation_euler = (rng.uniform(-0.25, 0.25), rng.uniform(-0.15, 0.15), rng.uniform(0, 6.28))
    sd = o.modifiers.new("bend", "SIMPLE_DEFORM")
    sd.deform_method, sd.angle, sd.deform_axis = "BEND", rng.uniform(-0.7, 0.7), "X"
    sub = o.modifiers.new("sub", "SUBSURF"); sub.subdivision_type = "SIMPLE"; sub.levels = sub.render_levels = 4
    sub.show_viewport = True
    o.modifiers.move(1, 0)
    PLACED.append((x, y, 1.0, 0.4))
g0, g1 = K * np.array([-5.6, 2.4]), K * np.array([-2.6, 5.4])
mid = (g0 + g1) / 2
ok = all(free(*(g0 + q * (g1 - g0)), 0.3, 0.9, vic=0.7, others=False) for q in np.linspace(0, 1, 9))
if ok:
    L_ = float(np.linalg.norm(g1 - g0))
    yaw_ = math.atan2(*(g1 - g0)[::-1])
    for dz, sz in ((0.2, (L_, 0.02, 0.4)), (0.0, (L_, 0.2, 0.025)), (0.4, (L_, 0.2, 0.025))):
        o = box("fallen_girder", (0, 0, dz), sz, steel_m, world=False)
        o.location = (mid[0], mid[1], 0.12 + dz)
        o.rotation_euler = (0.0, -0.08, yaw_)
    PLACED.append((mid[0], mid[1], L_ / 2, 0.6))
print(f"[props] fallen girder {'placed' if ok else 'skipped'}", flush=True)

# along the walls: shelving, barrels, crates, bags, tyres
for k, x in enumerate(np.arange(-BX + 2.5, BX - 2.0, 2.2)):
    if DOOR[0] - 0.8 < x < DOOR[1] + 0.8:
        continue
    if rng.random() < 0.75:
        place("worn_metal_rack", x, BY - 0.45, math.pi, 1.0)
    else:
        place("worn_metal_rack", x, BY - 1.3, math.pi + 0.2, 1.0, z=0.3, tilt=(math.radians(-78), 0))
for k, y in enumerate(np.arange(-BY + 3.0, BY - 2.5, 2.6)):
    if rng.random() < 0.7:
        place("steel_frame_shelves_01", BX - 0.4, y, math.pi / 2, 0.1)
for (x, y) in ((BX - 1.9, BY - 1.9), (BX - 1.1, BY - 2.5), (BX - 1.6, BY - 3.2), (BX - 1.0, BY - 3.9),
               (BX - 2.6, BY - 1.8)):
    place(["Barrel_01", "barrel_03"][int(rng.integers(2))], x, y, rng.uniform(0, 6.28), 1.0)
place("Barrel_01", BX - 3.2, BY - 2.9, 0.4, 1.0, z=0.28, tilt=(math.radians(90), 0))
for (x, y, yaw) in ((-BX + 0.9, -2.0, 0.0), (-BX + 0.9, -0.7, 0.05), (-BX + 0.95, -1.35, 0.02)):
    place("wooden_military_crate", x, y, math.pi / 2 + yaw, 1.0)
place("wooden_military_crate", -BX + 0.9, -1.3, math.pi / 2 + 0.1, 1.0, z=0.46)
for k in range(9):
    place("cement_bag", -BX + 1.1 + 0.5 * (k % 3) * 0.95, 5.0 + 0.75 * (k // 3), rng.uniform(-0.2, 0.2), 1.0,
          z=0.0 if k < 6 else 0.18)
place("ladder_sectioned_01", -BX + 0.35, -6.0, math.pi / 2, 1.0, z=0.0, tilt=(math.radians(-14), 0))
place("hand_truck", -BX + 1.7, -4.2, 0.6, 1.0)
for (x, y) in ((BX - 0.9, -6.5), (BX - 0.9, -7.2)):
    place("old_tyre", x, y, 0.0, 1.0, z=0.08, tilt=(math.radians(90), 0))
place("old_tyre", BX - 0.9, -6.85, 0.0, 1.0, z=0.24, tilt=(math.radians(90), 0))
place("concrete_road_barrier", DOOR[0] + 0.4, BY + 1.8, 0.15, 1.0)
place("concrete_road_barrier", DOOR[1] + 1.2, BY + 2.4, -0.4, 1.0, z=0.3, tilt=(math.radians(85), 0))
place("metal_trash_can", 6.5, BY - 0.6, 0.0, 1.0, keep=lambda n: "rust" not in n)
place("trashbag", 7.3, BY - 0.6, 0.0, 1.0)
place("trashbag", -6.6, -BY + 0.6, 1.0, 1.0)
# rescue staging area just south of the arena, by the home pad
YS = -h - 2.0  # staging line south of the arena
place("portable_generator", -2.6, YS, 0.3, 1.0)
place("metal_jerrycan", -1.8, YS - 0.4, 0.1, 1.0)
place("metal_jerrycan", -1.5, YS - 0.35, -0.15, 1.0)
place("propane_tank", -3.4, YS - 0.5, 0.0, 1.0)
place("wooden_crate_02", 3.6, YS - 0.3, 1.4, 1.0)
place("plastic_crate_03", 4.4, YS, 0.3, 1.0)
place("plastic_crate_03", 4.4, YS, 0.35, 1.0, z=0.27)
# small debris inside the arena (kept clear of the people, the pad and the path)
scatter("cardboard_box_01", 7, (-h + 0.2, h - 0.2, -h + 0.2, h - 0.2), s=(0.8, 1.1), vic=0.95)
scatter("plastic_crate_03", 4, (-h + 0.2, h - 0.2, -h + 0.2, h - 0.2), vic=0.95,
        tilt=lambda: (rng.choice([0.0, math.pi / 2]), 0.0))
scatter("trashbag", 3, (-h + 0.2, h - 0.2, -h + 0.2, h - 0.2), s=(0.8, 1.0), vic=0.95)
scatter("old_tyre", 2, (-h + 0.2, h - 0.2, -h + 0.2, h - 0.2), vic=1.0, z=0.08, tilt=lambda: (math.pi / 2, 0.0))
scatter("Barrel_01", 2, (-h + 0.2, h - 0.2, -h + 0.2, h - 0.2), vic=1.1, z=0.28, tilt=lambda: (math.pi / 2, 0.0))
scatter("cardboard_box_01", 12, (-BX + 0.6, BX - 0.6, -BY + 0.6, BY - 0.6), s=(0.8, 1.2), vic=1.0)

# work lights on tripods (warm), aimed at the arena
TRIPODS = [(K * -7.6, K * -8.6), (K * 8.0, K * -8.2), (K * -8.6, K * 7.6)]
for i, (x, y) in enumerate(TRIPODS):
    hgt = 2.4
    aim = Vector((0.0 - x, 0.0 - y, -hgt + 0.5)).normalized()
    for k in range(3):
        a_ = 2 * math.pi * k / 3
        p0 = Vector((x + 0.45 * math.cos(a_), y + 0.45 * math.sin(a_), 0))
        p1 = Vector((x, y, hgt - 0.1))
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.014, depth=(p1 - p0).length,
                                            location=(p0 + p1) / 2)
        lg = bpy.context.active_object
        lg.rotation_mode = "QUATERNION"
        lg.rotation_quaternion = (p1 - p0).to_track_quat("Z", "Y")
        lg.data.materials.append(steel_m)
    head = place("portable_searchlight", x, y, 0.0, 2.2, z=hgt - 0.2)
    head.rotation_mode = "QUATERNION"
    head.rotation_quaternion = aim.to_track_quat("Y", "Z")
    lt = link(bpy.data.objects.new(f"worklight{i}", bpy.data.lights.new(f"worklight{i}", "SPOT")))
    lt.data.energy = 2500.0
    lt.data.color = (1.0, 0.78, 0.55)
    lt.data.spot_size = math.radians(55)
    lt.data.spot_blend = 0.4
    lt.data.shadow_soft_size = 0.08
    lt.location = Vector((x, y, hgt)) + 0.25 * aim
    lt.rotation_mode = "QUATERNION"
    lt.rotation_quaternion = (-aim).to_track_quat("Z", "Y")

# dust in the air
vol_m = bpy.data.materials.new("dust")
vol_m.use_nodes = True
nt = vol_m.node_tree
nt.nodes.remove(nt.nodes["Principled BSDF"])
pv = nt.nodes.new("ShaderNodeVolumePrincipled")
pv.inputs["Color"].default_value = (0.92, 0.88, 0.8, 1)
pv.inputs["Density"].default_value = args.fog
pv.inputs["Anisotropy"].default_value = 0.55
nt.links.new(pv.outputs[0], nt.nodes["Material Output"].inputs["Volume"])
vol = box("dust", (0, 0, EAVE / 2), (2 * BX + 0.5, 2 * BY + 0.5, EAVE + 0.3), vol_m)

# ------------------------------------------------------------------ painted floor marks: arena edge + home pad
def paint_mat(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = 0.7
    tcx = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 6.0
    nz.inputs["Detail"].default_value = 10.0
    nt.links.new(tcx.outputs["Object"], nz.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.36, 0.46
    nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], b.inputs["Alpha"])  # worn paint: holes where the noise is low
    return m


edge_m = paint_mat("edge_paint", (0.75, 0.55, 0.05))
for sx, sy, lx, ly in ((0, -h, A + 0.1, 0.1), (0, h, A + 0.1, 0.1), (-h, 0, 0.1, A), (h, 0, 0.1, A)):
    mesh_obj("edge", [(sx - lx / 2, sy - ly / 2, 0.003), (sx + lx / 2, sy - ly / 2, 0.003),
                      (sx + lx / 2, sy + ly / 2, 0.003), (sx - lx / 2, sy + ly / 2, 0.003)], [(0, 1, 2, 3)], edge_m)
pad_m = paint_mat("pad_paint", (0.75, 0.75, 0.72))
prim("primitive_torus_add", "home_ring", pad_m, major_radius=0.55, minor_radius=0.03, location=(HOME[0], HOME[1], 0.0))
bpy.context.active_object.scale = (1, 1, 0.05)
bpy.ops.object.text_add(location=(HOME[0], HOME[1], 0.004))
tx = bpy.context.active_object
tx.data.body = "H"; tx.data.size = 0.6; tx.data.align_x = "CENTER"; tx.data.align_y = "CENTER"
tx.data.materials.append(pad_m)

# ------------------------------------------------------------------ victims (people: lying, sitting, standing)
# Realistic male/female base meshes from Blender Studio's CC0 Human Base Meshes bundle, given clothing zones and simple
# poses by blender_people.py. In the simulation the victims are points; positions here are exact.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_people as bpl  # noqa: E402

SKIN = [(0.80, 0.60, 0.48), (0.55, 0.38, 0.27), (0.70, 0.52, 0.40), (0.42, 0.28, 0.20), (0.62, 0.45, 0.33)]
JACKET = [(0.80, 0.32, 0.06), (0.10, 0.22, 0.45), (0.28, 0.32, 0.18), (0.55, 0.08, 0.08), (0.75, 0.62, 0.12),
          (0.2, 0.2, 0.22), (0.08, 0.36, 0.40), (0.40, 0.16, 0.36), (0.62, 0.62, 0.58), (0.15, 0.45, 0.2),
          (0.7, 0.45, 0.3), (0.3, 0.3, 0.5)]
PANTS = [(0.06, 0.08, 0.14), (0.16, 0.14, 0.11), (0.22, 0.24, 0.27), (0.25, 0.2, 0.12)]
HAIR = [(0.03, 0.02, 0.015), (0.12, 0.07, 0.03), (0.25, 0.18, 0.1), (0.05, 0.04, 0.03), (0.4, 0.35, 0.3)]
RING_MATS, RINGS = [], []


def cloth(name, color, rough=0.92):
    """Fabric with dust: base colour mixed toward a dust tone by a noise mask, fine bump."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tcx = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 9.0
    nz.inputs["Detail"].default_value = 8.0
    nt.links.new(tcx.outputs["Object"], nz.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 0.45, 0.75
    mr.inputs["To Max"].default_value = 0.65
    nt.links.new(nz.outputs["Fac"], mr.inputs["Value"])
    mx = nt.nodes.new("ShaderNodeMix")
    mx.data_type = "RGBA"
    nt.links.new(mr.outputs["Result"], mx.inputs["Factor"])
    mx.inputs[6].default_value = (*color, 1)
    mx.inputs[7].default_value = (0.36, 0.33, 0.29, 1)
    nt.links.new(mx.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    b.inputs["Sheen Weight"].default_value = 0.3
    n2 = nt.nodes.new("ShaderNodeTexNoise")
    n2.inputs["Scale"].default_value = 140.0
    nt.links.new(tcx.outputs["Object"], n2.inputs["Vector"])
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.25
    nt.links.new(n2.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs[0], b.inputs["Normal"])
    return m


def skin_mat(name, color):
    m = mat(name, color, rough=0.5)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Subsurface Weight"].default_value = 0.15
    b.inputs["Subsurface Radius"].default_value = (0.4, 0.2, 0.1)
    b.inputs["Subsurface Scale"].default_value = 0.01
    return m


BODIES = bpl.load_bodies(args.humans)
for o in BODIES.values():
    bpl.zone_faces(o.data)
    bpl.clothe(o.data)
    for k in range(5):
        o.data.materials.append(None)
VARIANTS = {}


def variant(g, kind, side):
    key = (g, kind, side)
    if key not in VARIANTS:
        me = bpl.pose_variant(BODIES[g], kind, side)
        VARIANTS[key] = (me, np.array([v.co[:] for v in me.vertices]))
    return VARIANTS[key]


def body_axis(p, yaw, kind):
    d = np.array([math.cos(yaw), math.sin(yaw)])
    span = {"lie": (-1.0, 0.72), "sit": (-0.15, 0.95), "stand": (-0.1, 0.1)}[kind]
    return [p + d * a for a in np.linspace(*span, 10)]


def clearance(p, yaw, kind, placed):
    pts = body_axis(p, yaw, kind)
    c = min((np.linalg.norm(a - b) for q, y2, k2 in placed for a in pts for b in body_axis(q, y2, k2)), default=9.0)
    c = min(c, min(np.linalg.norm(a - pl) - RPIL for a in pts for pl in PIL))
    c = min(c, min(h - abs(a).max() for a in pts) + 0.3)
    return c


def head_room(p):  # lowest flight altitude within 0.7 m of a point (inf if never close)
    d = np.hypot(POS[:, 0] - p[0], POS[:, 1] - p[1])
    return POS[d < 0.7, 2].min() if (d < 0.7).any() else np.inf


vr = np.random.default_rng(7)
NV = len(VICT)
# pose mix: about a quarter standing (only where the vehicle stays > 2.2 m above), a quarter sitting, rest lying
want = (["stand"] * max(1, NV // 4) + ["sit"] * max(1, NV // 4))
want += ["lie"] * (NV - len(want))
want = list(vr.permutation(want))
KIND = []
for i in range(NV):
    k = want[i]
    if k == "stand" and head_room(VICT[i]) < 2.2:
        k = "sit"
    KIND.append(k)
YAW, placed = [], []
for i, (x, y) in enumerate(VICT):
    p = np.array([x, y])
    cands = vr.permutation(np.linspace(0, 2 * math.pi, 48, endpoint=False))
    yaw = max(cands, key=lambda a: min(clearance(p, a, KIND[i], placed), 0.75))
    YAW.append(yaw)
    placed.append((p, yaw, KIND[i]))
print(f"[people] poses: {KIND}", flush=True)

for i, (x, y) in enumerate(VICT):
    root = link(bpy.data.objects.new(f"victim{i}", None))
    root.location = (x, y, 0)
    root.rotation_euler = (0, 0, YAW[i])
    s = vr.uniform(0.94, 1.04)
    root.scale = (s, s, s)
    g = "male" if (i % 2 == 0) else "female"
    side = 1 if vr.random() < 0.5 else -1
    kind = KIND[i]
    if kind == "lie":
        pose = "knee" if vr.random() < 0.35 else "plain"
        prone = vr.random() < 0.4
    else:
        pose, prone = kind, False
    me, Vm = variant(g, pose, side)
    ob = BODIES[g].copy()
    ob.data = me
    ob.name = f"person{i}"
    link(ob)
    ob.parent = root
    ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.matrix_basis = bpl.lying_matrix(Vm, prone=prone) if kind == "lie" else bpl.upright_matrix(Vm)
    mats_ = [cloth(f"jacket{i}", JACKET[i % len(JACKET)]), cloth(f"pants{i}", PANTS[i % len(PANTS)], 0.95),
             skin_mat(f"skin{i}", SKIN[i % len(SKIN)]), mat(f"shoe{i}", (0.03, 0.03, 0.03), rough=0.5),
             mat(f"hair{i}", HAIR[i % len(HAIR)], rough=0.6)]
    for k, m_ in enumerate(mats_):
        ob.material_slots[k].link = "OBJECT"
        ob.material_slots[k].material = m_
    # a few small chunks of debris around the people lying down
    if kind == "lie":
        for _ in range(int(vr.integers(2, 6))):
            me_, mw = chunk_me[int(vr.integers(len(chunk_me)))]
            o = link(bpy.data.objects.new("chunk", me_))
            q = np.array([-0.8, (1 if vr.random() < 0.5 else -1) * 0.12]) * vr.uniform(0.4, 1.0) + vr.normal(0, 0.15, 2)
            s_ = vr.uniform(0.8, 1.8)
            o.parent = root
            as_concrete(o)
            o.matrix_basis = (Matrix.Translation((q[0], q[1], vr.uniform(0.0, 0.05))) @
                              Euler(vr.uniform(0, 6.28, 3)).to_matrix().to_4x4() @ Matrix.Diagonal((s_, s_, s_, 1)) @ mw)
    # floor ring
    rm = glow_mat(f"ring{i}", (1.0, 0.12, 0.06), 3.0, 0.9, fade=(0.6, 1.4))
    ring = prim("primitive_torus_add", f"ring{i}", rm, major_radius=0.7, minor_radius=0.012,
                major_segments=128, minor_segments=8, location=(x, y, 0.015))
    ring.scale = (1, 1, 0.3)
    RING_MATS.append(rm)
    RINGS.append(ring)

# ------------------------------------------------------------------ Crazyflie
before = set(bpy.data.objects)
bpy.ops.wm.usd_import(filepath=args.crazyflie)
imported = [o for o in bpy.data.objects if o not in before]
cf = link(bpy.data.objects.new("crazyflie", None))
cf.rotation_mode = "QUATERNION"
Z0 = 0.015
CF_MATS = {"arms": mat("cf_arms", (0.04, 0.04, 0.045), rough=0.35, coat=0.5),
           "board": mat("cf_board", (0.03, 0.03, 0.035), rough=0.3, coat=0.8),
           "motor_mounts": mat("cf_mounts", (0.92, 0.92, 0.9), rough=0.25),
           "motors": mat("cf_motors", (0.55, 0.56, 0.58), rough=0.25, metal=1.0),
           "battery": mat("cf_battery", (0.75, 0.76, 0.78), rough=0.3, metal=0.6),
           "battery_holder": mat("cf_holder", (0.05, 0.05, 0.05), rough=0.5),
           "pin_racks": mat("cf_racks", (0.02, 0.02, 0.02), rough=0.5),
           "pins": mat("cf_pins", (0.85, 0.65, 0.2), rough=0.2, metal=1.0)}
prop_m = mat("cf_prop", (0.06, 0.06, 0.07), rough=0.4)
PROPS = []
for o in imported:
    if o.type != "MESH" or o.name.startswith("Cube"):
        continue
    mw = o.matrix_world.copy()
    o.parent = None
    o.data.transform(mw)
    o.matrix_world = Matrix.Identity(4)
    o.data.transform(Matrix.Translation((0, 0, -Z0)))
    o.data.materials.clear()
    base = o.name.split(".")[0]
    if base == "propeller":
        o.data.materials.append(prop_m)
        c = sum((Vector(v.co) for v in o.data.vertices), Vector()) / len(o.data.vertices)
        o.data.transform(Matrix.Translation(-c))
        o.location = c
        PROPS.append(o)
    else:
        o.data.materials.append(CF_MATS.get(base, CF_MATS["arms"]))
    o.parent = cf
    for p in o.data.polygons:
        p.use_smooth = True
for o in imported:
    if o.type != "MESH" or o.name.startswith("Cube"):
        bpy.data.objects.remove(o, do_unlink=True)
for i, o in enumerate(PROPS):
    o.rotation_mode = "XYZ"
    d = 1 if (o.location.x > 0) == (o.location.y > 0) else -1
    fc = o.driver_add("rotation_euler", 2)
    fc.driver.expression = f"{d} * frame * 1.9"
for name, pos, col in (("led_front_r", (0.033, 0.033, 0.013 - Z0 + 0.012), (1.0, 0.05, 0.02)),
                       ("led_front_g", (0.033, -0.033, 0.013 - Z0 + 0.012), (0.1, 1.0, 0.2)),
                       ("led_back_1", (-0.033, 0.033, 0.013 - Z0 + 0.012), (0.1, 0.35, 1.0)),
                       ("led_back_2", (-0.033, -0.033, 0.013 - Z0 + 0.012), (0.1, 0.35, 1.0))):
    o = prim("primitive_uv_sphere_add", name, glow_mat(name, col, 40.0, 1.0), segments=12, ring_count=6,
             radius=0.0028, location=pos)
    o.parent = cf

# ------------------------------------------------------------------ sensor light, path, fixes
spot = link(bpy.data.objects.new("sensor_light", bpy.data.lights.new("sensor_light", "SPOT")))
spot.data.spot_size = math.radians(2 * FOV)
spot.data.spot_blend = 0.08
spot.data.color = (0.62, 0.82, 1.0)
spot.data.shadow_soft_size = 0.01
SPOT_K = 30.0  # W per m^2 of altitude: same footprint brightness at any height
spot.data.energy = SPOT_K * 20

trail_m = glow_mat("trail", (0.12, 0.62, 1.0), 3.0, 0.85)
cu = bpy.data.curves.new("path", "CURVE")
cu.dimensions = "3D"
cu.bevel_depth = 0.0045
cu.bevel_resolution = 2
cu.bevel_factor_mapping_end = "SPLINE"
spl = cu.splines.new("POLY")
spl.points.add(NS - 1)
for i, p in enumerate(POS):
    spl.points[i].co = (p[0], p[1], p[2], 1)
trail = link(bpy.data.objects.new("path", cu))
trail.data.materials.append(trail_m)
nt = trail_m.node_tree
cd = nt.nodes.new("ShaderNodeCameraData")
mr = nt.nodes.new("ShaderNodeMapRange")
mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 1.5, 4.0
mr.inputs["To Max"].default_value = 0.85
nt.links.new(cd.outputs["View Distance"], mr.inputs["Value"])
nt.links.new(mr.outputs["Result"], nt.nodes["mix"].inputs[0])
for o in (trail,):
    o.visible_shadow = False

FIX_T = np.nonzero(FIX)[0] * DT
pulses = []
for j, tf in enumerate(FIX_T):
    pm_ = glow_mat(f"fix{j}", (1.0, 0.82, 0.3), 6.0, 0.0, fade=(1.2, 2.5))
    o = prim("primitive_torus_add", f"fix{j}", pm_, major_radius=1.0, minor_radius=0.006,
             major_segments=96, minor_segments=6)
    o.visible_shadow = False
    pulses.append((tf, o, pm_))
for r_ in RINGS:
    r_.visible_shadow = False

# ------------------------------------------------------------------ animation
def key_socket(sock, val, f):
    sock.default_value = val
    sock.keyframe_insert("default_value", frame=f)


for f in range(1, F_TOTAL + 1):
    t = sim_t(f)
    p = at(POS, t)
    cf.location = p
    cf.rotation_quaternion = quat_at(t)
    cf.keyframe_insert("location", frame=f)
    cf.keyframe_insert("rotation_quaternion", frame=f)
    spot.location = (p[0], p[1], p[2] - 0.03)
    spot.keyframe_insert("location", frame=f)
    cu.bevel_factor_end = t / T_END if T_END > 0 else 1.0
    cu.keyframe_insert("bevel_factor_end", frame=f)
    s = step_of(t)
    on = 0.0 if (DROP[s] and f <= F_INTRO + F_FLIGHT) else 1.0
    spot.data.energy = SPOT_K * max(p[2], 0.5) ** 2 * on
    spot.data.keyframe_insert("energy", frame=f)
for fc in spot.data.animation_data.action.fcurves:
    for kp in fc.keyframe_points:
        kp.interpolation = "CONSTANT"

first_found = [int(np.argmax(FOUND[:, k])) if FOUND[:, k].any() else None for k in range(len(VICT))]
RED, FLASH, GREEN = (1.0, 0.12, 0.06), (1.0, 0.92, 0.88), (0.15, 1.0, 0.35)
for k, (rm, ring) in enumerate(zip(RING_MATS, RINGS)):
    em = rm.node_tree.nodes["em"]
    key_socket(em.inputs["Color"], (*RED, 1), 1)
    key_socket(em.inputs["Strength"], 3.0, 1)
    ring.scale = (1, 1, 0.3); ring.keyframe_insert("scale", frame=1)
    hits = np.nonzero(np.diff(DETC[:, k]) > 0)[0] + 1
    for s in hits:
        if first_found[k] is not None and s >= first_found[k]:
            continue
        f0 = F_INTRO + 1 + int(round(s * DT * FPS))
        key_socket(em.inputs["Color"], (*RED, 1), f0 - 1)
        key_socket(em.inputs["Strength"], 3.0, f0 - 1)
        key_socket(em.inputs["Color"], (*FLASH, 1), f0)
        key_socket(em.inputs["Strength"], 12.0, f0)
        key_socket(em.inputs["Color"], (*RED, 1), f0 + 8)
        key_socket(em.inputs["Strength"], 3.0, f0 + 8)
    if first_found[k] is not None:
        f0 = F_INTRO + 1 + int(round(first_found[k] * DT * FPS))
        key_socket(em.inputs["Color"], (*RED, 1), f0 - 1)
        key_socket(em.inputs["Color"], (*GREEN, 1), f0)
        key_socket(em.inputs["Strength"], 3.0, f0 - 1)
        key_socket(em.inputs["Strength"], 14.0, f0)
        key_socket(em.inputs["Strength"], 4.0, f0 + 15)
        for ff, sc_ in ((f0 - 1, 1.0), (f0 + 5, 1.3), (f0 + 15, 1.0)):
            ring.scale = (sc_, sc_, 0.3)
            ring.keyframe_insert("scale", frame=ff)
    for fc in list(rm.node_tree.animation_data.action.fcurves) if rm.node_tree.animation_data else []:
        if fc.data_path.endswith("inputs[0].default_value"):
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"

for tf, o, pm_ in pulses:
    f0 = F_INTRO + 1 + int(round(tf * FPS))
    o.location = at(POS, min(tf, T_END))
    mixs = pm_.node_tree.nodes["alpha"].outputs[0]
    for ff, sc_, al in ((f0 - 1, 0.02, 0.0), (f0, 0.05, 0.9), (f0 + 20, 0.8, 0.0)):
        o.scale = (sc_, sc_, 1)
        o.keyframe_insert("scale", frame=ff)
        key_socket(mixs, al, ff)

# ------------------------------------------------------------------ camera
cam = link(bpy.data.objects.new("camera", bpy.data.cameras.new("camera")))
sc.camera = cam
tgt = link(bpy.data.objects.new("cam_target", None))
tt = cam.constraints.new("TRACK_TO")
tt.target, tt.track_axis, tt.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
cam.data.sensor_width = 36
cam.data.clip_start = 0.02
cam.data.dof.use_dof = True
cam.data.dof.focus_object = cf
cam.data.dof.aperture_blades = 7


def blocked(eye, p):
    for q in PIL:
        a, b = eye[:2], p[:2]
        ab = b - a
        u_ = np.clip(np.dot(q - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
        if np.linalg.norm(a + u_ * ab - q) < RPIL + 0.35 or np.linalg.norm(a - q) < RPIL + 1.2:
            return True
    return False


OUTWARD = gsmooth(np.unwrap(np.arctan2(SMOOTH[:, 1] - 0.0, SMOOTH[:, 0] + 1e-6)), 1.5)[:, 0]


def plan_az(swing_deg, period_s, dist, height, path):
    az = []
    for s_ in range(NS):
        t = s_ * DT
        want = OUTWARD[s_] + math.radians(swing_deg) * math.sin(2 * math.pi * t / period_s)
        p = path[s_]
        prev = az[-1] if az else want
        best, cost = want, 1e9
        for off in np.radians(np.arange(-180, 180, 10)):
            c_ = want + off
            e = p + np.array([dist * math.cos(c_), dist * math.sin(c_), height])
            if blocked(e, p) or max(abs(e[0]), abs(e[1])) > h + 3:
                continue
            dprev = abs((c_ - prev + math.pi) % (2 * math.pi) - math.pi)
            cst = 0.4 * abs(off) + dprev
            if cst < cost:
                best, cost = c_, cst
        az.append(prev + ((best - prev + math.pi) % (2 * math.pi) - math.pi))
    return gsmooth(np.array(az), 1.0)[:, 0]


AZ_CHASE = plan_az(35, 14.0, 0.8, 0.42, FAST)
AZ_ORBIT = plan_az(60, 11.0, 3.6, 2.0, SMOOTH)


def rig(name, f):
    """eye, target, lens (mm), f-stop"""
    t = sim_t(f)
    p, pf = at(SMOOTH, t), at(FAST, t)
    if name == "chase":
        az = at(AZ_CHASE, t)
        eye = pf + np.array([0.8 * math.cos(az), 0.8 * math.sin(az), 0.42])
        return eye, pf + np.array([0, 0, -0.09]), 45.0, 2.8
    if name == "orbit":
        az = at(AZ_ORBIT, t)
        eye = p + np.array([3.6 * math.cos(az), 3.6 * math.sin(az), 2.0])
        return eye, p + np.array([0, 0, -0.9]), 32.0, 5.6
    if name == "wide":
        eye = wide_eye(t)
        return eye, 0.45 * p + 0.55 * np.array([0.0, 0.0, 0.3]), 26.0, 11.0
    if name == "top":
        return np.array([0.0, -2.5 * K, 40.0 * K]), np.array([0.0, -0.4 * K, 0.0]), 58.0, 22.0
    if name == "hero":
        az = math.radians(235 + 12 * (f / FPS))
        eye = pf + np.array([0.34 * math.cos(az), 0.34 * math.sin(az), 0.13])
        return eye, pf + np.array([0, 0, -0.01]), 50.0, 2.0
    if name == "intro":
        return np.array([HOME[0] - 5.0, HOME[1] - 6.8, 5.0]), pf + np.array([0, 0, -0.4]), 28.0, 8.0
    raise KeyError(name)


fl = lambda t: F_INTRO + 1 + int(round(t * FPS))  # noqa: E731
CORNERS = [np.array([sx * (BX - 1.9), sy * (BY - 1.9), 7.3]) for sx in (-1, 1) for sy in (-1, 1)]
WIDE_SEGS = []  # (t0, t1, eye): one corner per wide shot, the one with the clearest view of the vehicle


def n_blocking(eye, p):
    a, b = eye[:2], p[:2]
    ab = b - a
    u_ = np.clip(((PIL - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    return int((np.linalg.norm(a + u_[:, None] * ab - PIL, axis=1) < RPIL + 0.5).sum())


def pick_corner(t0, t1):
    seg = SMOOTH[int(max(t0, 0) / DT):int(min(t1, T_END) / DT) + 1]
    def score(e):
        blk = np.mean([n_blocking(e, q) for q in seg[::10]])
        dist = np.mean(np.linalg.norm(seg[:, :2] - e[:2], axis=1))
        return -10 * blk - abs(dist - 0.95 * A)  # few pillars in the way, vehicle in the middle distance
    return max(CORNERS, key=score)


def wide_eye(t):
    for t0, t1, e in WIDE_SEGS:
        if t0 - 1e-6 <= t <= t1 + 1e-6:
            return e
    if not WIDE_SEGS:
        return CORNERS[0]
    return min(WIDE_SEGS, key=lambda g: min(abs(t - g[0]), abs(t - g[1])))[2]  # hold the nearest shot's corner
# intro -> hero -> repeating (chase, orbit, wide) holds with 2 s blends for the whole flight -> top view at the end
SCHED = [(1, "intro"), (int(0.2 * F_INTRO), "intro"), (F_INTRO - 10, "hero"), (fl(0.8), "hero"), (fl(3.0), "chase")]
CYCLE, BLEND = [("chase", 3.5), ("orbit", 4.5), ("wide", 5.5)], 2.0
cur, ci = 3.0, 0
while True:
    name, hold = CYCLE[ci % 3]
    if cur + hold > T_END - 0.5:
        break
    if name == "wide":
        WIDE_SEGS.append((cur - BLEND, cur + hold + BLEND, pick_corner(cur - BLEND, cur + hold + BLEND)))
    SCHED.append((fl(cur + hold), name))
    cur += hold + BLEND
    if cur > T_END - 0.5:
        break
    ci += 1
    SCHED.append((fl(cur), CYCLE[ci % 3][0]))
SCHED += [(F_INTRO + F_FLIGHT + 10, SCHED[-1][1]), (F_INTRO + F_FLIGHT + int(3.2 * FPS), "top"), (F_TOTAL, "top")]
F_TOP = F_INTRO + F_FLIGHT + 10


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def push_out(eye):
    for (x, y) in PIL:
        d = np.array([eye[0] - x, eye[1] - y])
        n = np.linalg.norm(d)
        if n < RPIL + 0.25:
            eye[:2] = np.array([x, y]) + d / max(n, 1e-6) * (RPIL + 0.25)
    return eye


for f in range(1, F_TOTAL + 1):
    for (fa, ra), (fb, rb) in zip(SCHED[:-1], SCHED[1:]):
        if fa <= f <= fb:
            break
    wgt = smoothstep((f - fa) / max(fb - fa, 1))
    ea, ta, la, na = rig(ra, f)
    eb, tb, lb, nb = rig(rb, f)
    eye = push_out((1 - wgt) * ea + wgt * eb)
    eye[2] = max(eye[2], 0.35)
    cam.location = eye
    tgt.location = (1 - wgt) * ta + wgt * tb
    cam.data.lens = (1 - wgt) * la + wgt * lb
    cam.data.dof.aperture_fstop = math.exp((1 - wgt) * math.log(na) + wgt * math.log(nb))
    cam.keyframe_insert("location", frame=f)
    tgt.keyframe_insert("location", frame=f)
    cam.data.keyframe_insert("lens", frame=f)
    cam.data.dof.keyframe_insert("aperture_fstop", frame=f)

# roof sheets and roof steel are hidden from the camera only for the closing top view (still cast light/shadow)
ROOF += [o for o in bpy.data.objects if o.name.split(".")[0] in ("girder_w", "girder_f", "purlin") or
         o.name.startswith(("cap", "tie"))]
try:
    for o in ROOF:
        for ff, vis in ((F_TOP - 1, True), (F_TOP, False)):
            o.visible_camera = vis
            o.keyframe_insert("visible_camera", frame=ff)
except Exception as ex:  # noqa: BLE001
    print(f"[roof] could not animate camera visibility: {ex}", flush=True)

# ------------------------------------------------------------------ render settings
sc.render.engine = "CYCLES"
cy = sc.cycles
cy.device = "GPU"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for dv in prefs.devices:
    dv.use = dv.type == "OPTIX"
cy.samples = args.samples
cy.use_adaptive_sampling = True
cy.adaptive_threshold = 0.02
cy.use_denoising = True
cy.denoiser = "OPTIX"
cy.max_bounces = 6
cy.diffuse_bounces = 3
cy.glossy_bounces = 3
cy.volume_bounces = 0
cy.transparent_max_bounces = 16
cy.volume_step_rate = 2.0
cy.sample_clamp_indirect = 6.0
sc.render.use_motion_blur = True
sc.render.motion_blur_shutter = 0.3
sc.render.use_persistent_data = True
sc.render.resolution_x, sc.render.resolution_y = args.res
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = args.exposure
sc.use_nodes = True
cnt = sc.node_tree
rl, comp = cnt.nodes["Render Layers"], cnt.nodes["Composite"]
gl = cnt.nodes.new("CompositorNodeGlare")
try:
    gl.glare_type = "BLOOM"
except TypeError:
    gl.glare_type = "FOG_GLOW"
gl.quality = "HIGH"
try:
    gl.mix = -0.6
    gl.threshold = 1.5
    gl.size = 7
except AttributeError:
    pass
cnt.links.new(rl.outputs["Image"], gl.inputs["Image"])
cnt.links.new(gl.outputs["Image"], comp.inputs["Image"])

os.makedirs(args.out, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(args.out, "warehouse_scene.blend"))
print(f"[blend] frames {F_TOTAL} (intro {F_INTRO}, flight {F_FLIGHT}), fixes {len(FIX_T)}, "
      f"objects {len(bpy.data.objects)}, found at steps {first_found}", flush=True)
if args.no_render:
    sys.exit(0)
if args.still:
    for f in args.still:
        sc.frame_set(f)
        sc.render.filepath = os.path.join(args.out, "stills", f"still_{f:04d}.png")
        bpy.ops.render.render(write_still=True)
        print(f"[still] {sc.render.filepath}", flush=True)
else:
    a, b = args.frames or (1, F_TOTAL)
    sc.frame_start, sc.frame_end = a, min(b, F_TOTAL)
    sc.render.filepath = os.path.join(args.out, "frames", "")
    sc.render.use_overwrite = False
    sc.render.use_placeholder = True
    bpy.ops.render.render(animation=True)
