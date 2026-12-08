"""Blender (Cycles) replay of one exported flight (export_flight.py) for the paper video.

Builds the 12 m arena (concrete floor with a 1 m grid, pillars, home pad), the Crazyflie 2 mesh (the model shipped
with NVIDIA Warp, at true scale, spinning propellers, status LEDs), the victims (drawn as people lying on the floor;
in the simulation they are points) with beacon rings (red = not yet confirmed, amber flash = counted detection,
green = confirmed), the downward sensor footprint (radius = altitude x tan 35 deg, dimmed during sensor dropout),
GPS position fixes (yellow pulses) and the flown path. Pose, detections, fixes and dropout come from the npz, step by
step (20 Hz, interpolated to 30 fps). The camera is keyframed from blended rigs (close chase, medium orbit, wide
corner, top view). Saves the .blend and renders PNG frames; compose_flight_video.py adds the text and encodes.

    blender -b -P scripts/uav_research/blender_flight_video.py -- --flight <npz> --out <dir> [--frames A B]
        [--samples 48] [--res 1920 1080] [--still F ...]   (--still renders only these frames, for checks)
"""

import argparse
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
ap = argparse.ArgumentParser()
ap.add_argument("--flight", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--crazyflie", default=os.path.expanduser(
    "~/miniconda3/envs/env_isaaclab/lib/python3.11/site-packages/isaacsim/extscache/omni.warp.core-1.8.2+lx64/"
    "warp/examples/assets/crazyflie.usd"))
ap.add_argument("--frames", type=int, nargs=2, default=None)
ap.add_argument("--still", type=int, nargs="*", default=None)
ap.add_argument("--samples", type=int, default=48)
ap.add_argument("--res", type=int, nargs=2, default=[1920, 1080])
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
NS = len(POS)
HOME = POS[0].copy()  # the vehicle starts above its home pad
T_END = (NS - 1) * DT
F_INTRO, F_FLIGHT = int(INTRO_S * FPS), int(round(T_END * FPS))
F_TOTAL = F_INTRO + F_FLIGHT + int(OUTRO_S * FPS)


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


# smoothed path for the camera (Gaussian, sigma 0.6 s)
def gsmooth(x, sigma_s):
    n = int(3 * sigma_s / DT) + 1
    k = np.exp(-0.5 * (np.arange(-n, n + 1) * DT / sigma_s) ** 2)
    k /= k.sum()
    x = np.asarray(x, float).reshape(len(x), -1)
    return np.stack([np.convolve(np.pad(x[:, i], n, mode="edge"), k, mode="valid") for i in range(x.shape[1])], 1)


SMOOTH = gsmooth(POS, 0.6)
FAST = gsmooth(POS, 0.12)

# ------------------------------------------------------------------ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = FPS
sc.frame_start, sc.frame_end = 1, F_TOTAL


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


def glow_mat(name, color, strength, alpha):
    """Emission mixed with transparency; the 'Mix' factor (opacity) and 'Emission' colour/strength are animatable."""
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
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    return m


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


# world: soft sky + sun
w = bpy.data.worlds.new("sky")
sc.world = w
w.use_nodes = True
nt = w.node_tree
sky = nt.nodes.new("ShaderNodeTexSky")
sky.sky_type = "NISHITA"
sky.sun_elevation = math.radians(28)
sky.sun_rotation = math.radians(215)
sky.sun_disc = False
bg = nt.nodes["Background"]
bg.inputs["Strength"].default_value = 0.12
nt.links.new(sky.outputs[0], bg.inputs[0])
sun = link(bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")))
sun.data.energy = 4.0
sun.data.angle = math.radians(4)
sun.data.color = (1.0, 0.88, 0.74)
sun.rotation_euler = (math.radians(62), 0, math.radians(215 - 90))

# floor: concrete with a 1 m grid inside the arena, darker ground outside
floor_m = bpy.data.materials.new("concrete")
floor_m.use_nodes = True
nt = floor_m.node_tree
bsdf = nt.nodes["Principled BSDF"]
tc = nt.nodes.new("ShaderNodeTexCoord")
noise = nt.nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 1.6
noise.inputs["Detail"].default_value = 9.0
nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
ramp = nt.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].color = (0.17, 0.17, 0.165, 1)
ramp.color_ramp.elements[1].color = (0.27, 0.27, 0.26, 1)
nt.links.new(noise.outputs["Fac"], ramp.inputs[0])
sep = nt.nodes.new("ShaderNodeSeparateXYZ")
nt.links.new(tc.outputs["Object"], sep.inputs[0])
lines = []
for ax in ("X", "Y"):
    a1 = nt.nodes.new("ShaderNodeMath"); a1.operation = "ADD"; a1.inputs[1].default_value = 0.5
    nt.links.new(sep.outputs[ax], a1.inputs[0])
    fr = nt.nodes.new("ShaderNodeMath"); fr.operation = "FRACT"; nt.links.new(a1.outputs[0], fr.inputs[0])
    s1 = nt.nodes.new("ShaderNodeMath"); s1.operation = "SUBTRACT"; s1.inputs[1].default_value = 0.5
    nt.links.new(fr.outputs[0], s1.inputs[0])
    ab = nt.nodes.new("ShaderNodeMath"); ab.operation = "ABSOLUTE"; nt.links.new(s1.outputs[0], ab.inputs[0])
    lt = nt.nodes.new("ShaderNodeMath"); lt.operation = "LESS_THAN"; lt.inputs[1].default_value = 0.012
    nt.links.new(ab.outputs[0], lt.inputs[0])
    lines.append(lt)
mx = nt.nodes.new("ShaderNodeMath"); mx.operation = "MAXIMUM"
nt.links.new(lines[0].outputs[0], mx.inputs[0]); nt.links.new(lines[1].outputs[0], mx.inputs[1])
mixc = nt.nodes.new("ShaderNodeMix"); mixc.data_type = "RGBA"
nt.links.new(mx.outputs[0], mixc.inputs["Factor"])
nt.links.new(ramp.outputs[0], mixc.inputs[6])
mixc.inputs[7].default_value = (0.42, 0.42, 0.40, 1)
nt.links.new(mixc.outputs[2], bsdf.inputs["Base Color"])
bsdf.inputs["Roughness"].default_value = 0.85
bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.15
n2 = nt.nodes.new("ShaderNodeTexNoise"); n2.inputs["Scale"].default_value = 40.0
nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])
nt.links.new(n2.outputs["Fac"], bump.inputs["Height"]); nt.links.new(bump.outputs[0], bsdf.inputs["Normal"])
h = A / 2
mesh_obj("arena_floor", [(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [(0, 1, 2, 3)], floor_m)
ground_m = mat("ground", (0.035, 0.038, 0.042), rough=0.95)
G = 120
mesh_obj("ground", [(-G, -G, -0.01), (G, -G, -0.01), (G, G, -0.01), (-G, G, -0.01)], [(0, 1, 2, 3)], ground_m)
edge_m = mat("edge", (0.95, 0.72, 0.08), rough=0.6, emit=(1.0, 0.7, 0.05), strength=0.4)
for sx, sy, lx, ly in ((0, -h, A + 0.08, 0.08), (0, h, A + 0.08, 0.08), (-h, 0, 0.08, A), (h, 0, 0.08, A)):
    mesh_obj("edge", [(sx - lx / 2, sy - ly / 2, 0.003), (sx + lx / 2, sy - ly / 2, 0.003),
                      (sx + lx / 2, sy + ly / 2, 0.003), (sx - lx / 2, sy + ly / 2, 0.003)], [(0, 1, 2, 3)], edge_m)

# pillars
pil_m = mat("pillar", (0.38, 0.37, 0.355), rough=0.75)
for i, (x, y) in enumerate(PIL):
    o = prim("primitive_cylinder_add", f"pillar{i}", pil_m, vertices=64, radius=RPIL, depth=CEIL,
             location=(x, y, CEIL / 2))
    bv = o.modifiers.new("bevel", "BEVEL"); bv.width = 0.03; bv.segments = 3; bv.limit_method = "ANGLE"

# home pad
pad_m = mat("pad", (0.08, 0.09, 0.1), rough=0.6)
white_m = mat("pad_white", (0.9, 0.9, 0.9), rough=0.5)
prim("primitive_cylinder_add", "home_pad", pad_m, vertices=64, radius=0.45, depth=0.02,
     location=(HOME[0], HOME[1], 0.01))
prim("primitive_torus_add", "home_ring", white_m, major_radius=0.38, minor_radius=0.015,
     location=(HOME[0], HOME[1], 0.02))
bpy.ops.object.text_add(location=(HOME[0], HOME[1], 0.021))
tx = bpy.context.active_object
tx.data.body = "H"; tx.data.size = 0.42; tx.data.align_x = "CENTER"; tx.data.align_y = "CENTER"
tx.data.materials.append(white_m)

# ------------------------------------------------------------------ victims
SKIN = [(0.80, 0.60, 0.48), (0.55, 0.38, 0.27), (0.70, 0.52, 0.40), (0.42, 0.28, 0.20)]
JACKET = [(0.95, 0.42, 0.08), (0.12, 0.30, 0.65), (0.35, 0.40, 0.22), (0.75, 0.10, 0.12), (0.92, 0.80, 0.15),
          (0.25, 0.25, 0.28), (0.10, 0.50, 0.55), (0.55, 0.20, 0.50), (0.85, 0.85, 0.82)]
PANTS = [(0.10, 0.12, 0.20), (0.20, 0.18, 0.15), (0.30, 0.32, 0.36)]
rng = np.random.default_rng(7)
RING_MATS, RINGS = [], []


def skin_part(name, verts, edges, radii, m, parent):
    """Smooth limb/torso from a stick skeleton (skin modifier + subdivision)."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, edges, [])
    o = link(bpy.data.objects.new(name, me))
    sk = o.modifiers.new("skin", "SKIN")
    sk.use_smooth_shade = True
    for i, r in enumerate(radii):
        o.data.skin_vertices[0].data[i].radius = r
    o.data.skin_vertices[0].data[0].use_root = True
    sub = o.modifiers.new("sub", "SUBSURF")
    sub.levels = sub.render_levels = 2
    o.data.materials.append(m)
    o.parent = parent
    return o


def body_axis(p, yaw):  # feet and head end of a lying person centred on p
    d = np.array([math.cos(yaw), math.sin(yaw)])
    return [p + d * a for a in np.linspace(-1.0, 0.72, 12)]


def clearance(p, yaw, placed):
    pts = body_axis(p, yaw)
    c = min((np.linalg.norm(a - b) for q, y2 in placed for a in pts for b in body_axis(q, y2)), default=9.0)
    c = min(c, min(np.linalg.norm(a - pl) - RPIL for a in pts for pl in PIL))
    c = min(c, min(h - abs(a).max() for a in pts) + 0.3)  # stay on the floor
    return c


# orient each person so bodies do not overlap each other, the pillars or the arena edge
YAW, placed = [], []
for i, (x, y) in enumerate(VICT):
    p = np.array([x, y])
    cands = rng.permutation(np.linspace(0, 2 * math.pi, 48, endpoint=False))
    yaw = max(cands, key=lambda a: min(clearance(p, a, placed), 0.75))
    YAW.append(yaw)
    placed.append((p, yaw))

for i, (x, y) in enumerate(VICT):
    root = link(bpy.data.objects.new(f"victim{i}", None))
    root.location = (x, y, 0)
    root.rotation_euler = (0, 0, YAW[i])
    s = rng.uniform(0.92, 1.03)
    root.scale = (s, s, s)
    jm = mat(f"jacket{i}", JACKET[i % len(JACKET)], rough=0.8)
    sm = mat(f"skin{i}", SKIN[i % len(SKIN)], rough=0.55)
    pm = mat(f"pants{i}", PANTS[i % len(PANTS)], rough=0.85)
    X = 0.2  # body origin between chest and pelvis
    # torso and arms (jacket)
    tv = [(0 - X, 0, 0.11), (0.45 - X, 0, 0.12), (0.60 - X, 0, 0.11)]
    te, tr = [(0, 1), (1, 2)], [(0.15, 0.10), (0.18, 0.10), (0.07, 0.06)]
    for sy in (-1, 1):
        a = rng.uniform(0.12, 0.75)  # arm angle away from the body
        b = a + rng.uniform(-0.3, 0.3)
        sh = np.array([0.52 - X, sy * 0.19])
        el = sh + 0.28 * np.array([-math.cos(a), sy * math.sin(a)])
        ha = el + 0.26 * np.array([-math.cos(b), sy * math.sin(b)])
        n0 = len(tv)
        tv += [(sh[0], sh[1], 0.11), (el[0], el[1], 0.065), (ha[0], ha[1], 0.05)]
        te += [(1, n0), (n0, n0 + 1), (n0 + 1, n0 + 2)]
        tr += [(0.065, 0.065), (0.05, 0.05), (0.042, 0.042)]
    skin_part("torso", tv, te, tr, jm, root)
    # legs (trousers); one knee sometimes bent up
    lv, le, lr = [(0.02 - X, 0, 0.11)], [], [(0.13, 0.09)]
    for sy in (-1, 1):
        sp = rng.uniform(0.02, 0.22)
        bent = rng.random() < 0.35
        hp = np.array([0.0 - X, sy * 0.1])
        kn = hp + 0.44 * np.array([-math.cos(sp), sy * math.sin(sp)])
        ft = kn + 0.42 * np.array([-math.cos(sp * 1.3), sy * math.sin(sp * 1.3)])
        if bent:
            kn = hp + 0.36 * np.array([-1.0, sy * 0.25]); ft = hp + 0.62 * np.array([-1.0, sy * 0.3])
        n0 = len(lv)
        lv += [(hp[0], hp[1], 0.10), (kn[0], kn[1], 0.30 if bent else 0.08), (ft[0], ft[1], 0.06)]
        le += [(0, n0), (n0, n0 + 1), (n0 + 1, n0 + 2)]
        lr += [(0.085, 0.085), (0.062, 0.062), (0.05, 0.05)]
    skin_part("legs", lv, le, lr, pm, root)
    hd = prim("primitive_uv_sphere_add", "head", sm, segments=32, ring_count=16, location=(0.76 - X, 0, 0.11))
    hd.scale = (0.115, 0.095, 0.105)
    hd.parent = root
    # beacon ring
    rm = glow_mat(f"ring{i}", (1.0, 0.12, 0.06), 6.0, 1.0)
    ring = prim("primitive_torus_add", f"ring{i}", rm, major_radius=0.62, minor_radius=0.016,
                major_segments=96, minor_segments=12, location=(x, y, 0.03))
    RING_MATS.append(rm)
    RINGS.append(ring)

# ------------------------------------------------------------------ Crazyflie
before = set(bpy.data.objects)
bpy.ops.wm.usd_import(filepath=args.crazyflie)
imported = [o for o in bpy.data.objects if o not in before]
cf = link(bpy.data.objects.new("crazyflie", None))
cf.rotation_mode = "QUATERNION"
Z0 = 0.015  # mesh height of the body centre (Isaac root frame)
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
for i, o in enumerate(PROPS):  # spin; adjacent props turn in opposite directions; motion blur smears them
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

# ------------------------------------------------------------------ sensor footprint, path, fixes
cone_m = glow_mat("cone", (0.35, 0.7, 1.0), 1.2, 0.05)
bpy.ops.mesh.primitive_cone_add(vertices=96, radius1=1.0, radius2=0.0, depth=1.0, end_fill_type="NOTHING")
cone = bpy.context.active_object
cone.name = "sensor_cone"
cone.data.transform(Matrix.Translation((0, 0, -0.5)))
cone.data.materials.append(cone_m)
bpy.ops.object.shade_smooth()
disc_m = bpy.data.materials.new("footprint")
disc_m.use_nodes = True
nt = disc_m.node_tree
nt.nodes.clear()
out = nt.nodes.new("ShaderNodeOutputMaterial")
tc = nt.nodes.new("ShaderNodeTexCoord")
ln = nt.nodes.new("ShaderNodeVectorMath"); ln.operation = "LENGTH"
nt.links.new(tc.outputs["Object"], ln.inputs[0])
rp = nt.nodes.new("ShaderNodeValToRGB")
rp.color_ramp.elements[0].position = 0.0; rp.color_ramp.elements[0].color = (0.03, 0.03, 0.03, 1)
rp.color_ramp.elements[1].position = 0.94; rp.color_ramp.elements[1].color = (0.10, 0.10, 0.10, 1)
e = rp.color_ramp.elements.new(0.985); e.color = (1, 1, 1, 1)
e = rp.color_ramp.elements.new(1.0); e.color = (0, 0, 0, 1)
nt.links.new(ln.outputs["Value"], rp.inputs[0])
onv = nt.nodes.new("ShaderNodeValue"); onv.name = "on"; onv.outputs[0].default_value = 1.0
mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"
nt.links.new(rp.outputs["Color"], mul.inputs[0]); nt.links.new(onv.outputs[0], mul.inputs[1])
em = nt.nodes.new("ShaderNodeEmission"); em.inputs["Color"].default_value = (0.35, 0.7, 1.0, 1)
em.inputs["Strength"].default_value = 2.0
tr = nt.nodes.new("ShaderNodeBsdfTransparent")
mix = nt.nodes.new("ShaderNodeMixShader")
nt.links.new(mul.outputs[0], mix.inputs[0]); nt.links.new(tr.outputs[0], mix.inputs[1])
nt.links.new(em.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], out.inputs[0])
bpy.ops.mesh.primitive_circle_add(vertices=96, radius=1.0, fill_type="NGON", location=(0, 0, 0.006))
disc = bpy.context.active_object
disc.name = "footprint"
disc.data.materials.append(disc_m)

trail_m = glow_mat("trail", (0.12, 0.62, 1.0), 4.0, 1.0)
cu = bpy.data.curves.new("path", "CURVE")
cu.dimensions = "3D"
cu.bevel_depth = 0.008
cu.bevel_resolution = 3
cu.bevel_factor_mapping_end = "SPLINE"
spl = cu.splines.new("POLY")
spl.points.add(NS - 1)
for i, p in enumerate(POS):
    spl.points[i].co = (p[0], p[1], p[2], 1)
trail = link(bpy.data.objects.new("path", cu))
trail.data.materials.append(trail_m)
# fade the path out within ~1.5 m of the camera so close shots are not crossed by it
nt = trail_m.node_tree
cd = nt.nodes.new("ShaderNodeCameraData")
mr = nt.nodes.new("ShaderNodeMapRange")
mr.inputs["From Min"].default_value, mr.inputs["From Max"].default_value = 1.5, 4.0
nt.links.new(cd.outputs["View Distance"], mr.inputs["Value"])
nt.links.new(mr.outputs["Result"], nt.nodes["mix"].inputs[0])
# faint ground track under the path
cu2 = cu.copy()
cu2.bevel_depth = 0.02
for i, p in enumerate(POS):
    cu2.splines[0].points[i].co = (p[0], p[1], 0.008, 1)
gtrack = link(bpy.data.objects.new("ground_track", cu2))
gtrack.data.materials.append(glow_mat("ground_track", (0.12, 0.62, 1.0), 1.0, 0.3))

FIX_T = np.nonzero(FIX)[0] * DT
pulses = []
for j, tf in enumerate(FIX_T):
    for r in range(2):  # two staggered rings per fix
        pm_ = glow_mat(f"fix{j}_{r}", (1.0, 0.82, 0.25), 12.0, 0.0)
        o = prim("primitive_torus_add", f"fix{j}_{r}", pm_, major_radius=1.0, minor_radius=0.012,
                 major_segments=96, minor_segments=8)
        pulses.append((tf + 0.18 * r, o, pm_))

# ------------------------------------------------------------------ animation
def key_socket(sock, val, f, constant=False):
    sock.default_value = val
    sock.keyframe_insert("default_value", frame=f)


for f in range(1, F_TOTAL + 1):
    t = sim_t(f)
    p = at(POS, t)
    cf.location = p
    cf.rotation_quaternion = quat_at(t)
    cf.keyframe_insert("location", frame=f)
    cf.keyframe_insert("rotation_quaternion", frame=f)
    r = float(at(RFP, t))
    cone.location = p
    cone.scale = (r, r, max(p[2] - 0.006, 0.01))
    cone.keyframe_insert("location", frame=f)
    cone.keyframe_insert("scale", frame=f)
    disc.location = (p[0], p[1], 0.006)
    disc.scale = (r, r, 1)
    disc.keyframe_insert("location", frame=f)
    disc.keyframe_insert("scale", frame=f)
    cu.bevel_factor_end = t / T_END if T_END > 0 else 1.0
    cu.keyframe_insert("bevel_factor_end", frame=f)
    cu2.bevel_factor_end = cu.bevel_factor_end
    cu2.keyframe_insert("bevel_factor_end", frame=f)
    s = step_of(t)
    on = 0.0 if (DROP[s] and f <= F_INTRO + F_FLIGHT) else 1.0
    key_socket(disc_m.node_tree.nodes["on"].outputs[0], on, f)
    key_socket(cone_m.node_tree.nodes["mix"].inputs[0], 0.05 * on + 0.01, f)

# victims: red until confirmed; amber flash on each counted detection; green with a short pop when confirmed
first_found = [int(np.argmax(FOUND[:, k])) if FOUND[:, k].any() else None for k in range(len(VICT))]
RED, AMBER, GREEN = (1.0, 0.12, 0.06), (1.0, 0.92, 0.88), (0.1, 1.0, 0.3)  # AMBER: white-hot flash per counted detection
for k, (rm, ring) in enumerate(zip(RING_MATS, RINGS)):
    em, col = rm.node_tree.nodes["em"], RED
    key_socket(em.inputs["Color"], (*RED, 1), 1)
    key_socket(em.inputs["Strength"], 6.0, 1)
    ring.scale = (1, 1, 1); ring.keyframe_insert("scale", frame=1)
    hits = np.nonzero(np.diff(DETC[:, k]) > 0)[0] + 1
    for s in hits:
        if first_found[k] is not None and s >= first_found[k]:
            continue
        f0 = F_INTRO + 1 + int(round(s * DT * FPS))
        key_socket(em.inputs["Color"], (*RED, 1), f0 - 1)
        key_socket(em.inputs["Strength"], 6.0, f0 - 1)
        key_socket(em.inputs["Color"], (*AMBER, 1), f0)
        key_socket(em.inputs["Strength"], 25.0, f0)
        key_socket(em.inputs["Color"], (*RED, 1), f0 + 8)
        key_socket(em.inputs["Strength"], 6.0, f0 + 8)
    if first_found[k] is not None:
        f0 = F_INTRO + 1 + int(round(first_found[k] * DT * FPS))
        key_socket(em.inputs["Color"], (*RED, 1), f0 - 1)
        key_socket(em.inputs["Color"], (*GREEN, 1), f0)
        key_socket(em.inputs["Strength"], 6.0, f0 - 1)
        key_socket(em.inputs["Strength"], 30.0, f0)
        key_socket(em.inputs["Strength"], 8.0, f0 + 15)
        for ff, sc_ in ((f0 - 1, 1.0), (f0 + 5, 1.45), (f0 + 15, 1.0)):
            ring.scale = (sc_, sc_, 1)
            ring.keyframe_insert("scale", frame=ff)
    for fc in list(rm.node_tree.animation_data.action.fcurves) if rm.node_tree.animation_data else []:
        if fc.data_path.endswith("inputs[0].default_value"):  # colour: hold, no blending through odd hues
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"

# GPS pulses: expand from the vehicle and fade
for tf, o, pm_ in pulses:
    f0 = F_INTRO + 1 + int(round(tf * FPS))
    p = at(POS, min(tf, T_END))
    o.location = p
    mixs = pm_.node_tree.nodes["mix"].inputs[0]
    for ff, sc_, al in ((f0 - 1, 0.02, 0.0), (f0, 0.05, 1.0), (f0 + 22, 1.1, 0.0)):
        o.scale = (sc_, sc_, 1)
        o.keyframe_insert("scale", frame=ff)
        key_socket(mixs, al, ff)

# dropout and sensor on/off: hold values between steps
for m_ in (disc_m, cone_m):
    ad = m_.node_tree.animation_data
    for fc in ad.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"

# ------------------------------------------------------------------ camera
cam = link(bpy.data.objects.new("camera", bpy.data.cameras.new("camera")))
sc.camera = cam
tgt = link(bpy.data.objects.new("cam_target", None))
tt = cam.constraints.new("TRACK_TO")
tt.target, tt.track_axis, tt.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
cam.data.sensor_width = 36


def blocked(eye, p):
    """True if the line of sight eye -> p passes through a pillar (pillars reach the ceiling)."""
    for q in PIL:
        a, b = eye[:2], p[:2]
        ab = b - a
        u_ = np.clip(np.dot(q - a, ab) / max(np.dot(ab, ab), 1e-9), 0, 1)
        if np.linalg.norm(a + u_ * ab - q) < RPIL + 0.35 or np.linalg.norm(a - q) < RPIL + 1.2:
            return True
    return False


OUTWARD = gsmooth(np.unwrap(np.arctan2(SMOOTH[:, 1] - 0.0, SMOOTH[:, 0] + 1e-6)), 1.5)[:, 0]


def plan_az(swing_deg, period_s, dist, height, path):
    """Per-step camera azimuth: on the far side of the vehicle from the arena centre (looking in, so the arena is
    the background), swinging slowly by +-swing, moved to the nearest clear view if a pillar is in the way."""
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
            cst = 0.4 * abs(off) + dprev  # stay near the previous view (no sudden swings), then near the wanted one
            if cst < cost:
                best, cost = c_, cst
        az.append(prev + ((best - prev + math.pi) % (2 * math.pi) - math.pi))
    return gsmooth(np.array(az), 1.0)[:, 0]


AZ_CHASE = plan_az(35, 14.0, 0.8, 0.42, FAST)
AZ_ORBIT = plan_az(60, 11.0, 3.6, 2.0, SMOOTH)


def rig(name, f):
    t = sim_t(f)
    p, pf = at(SMOOTH, t), at(FAST, t)
    if name == "chase":  # close, behind and above the vehicle
        az = at(AZ_CHASE, t)
        eye = pf + np.array([0.8 * math.cos(az), 0.8 * math.sin(az), 0.42])
        return eye, pf + np.array([0, 0, -0.09]), 45.0
    if name == "orbit":
        az = at(AZ_ORBIT, t)
        eye = p + np.array([3.6 * math.cos(az), 3.6 * math.sin(az), 2.0])
        return eye, p + np.array([0, 0, -0.9]), 32.0
    if name == "wide":
        eye = np.array([-9.5, -10.5, 8.5])
        return eye, 0.35 * p + 0.65 * np.array([0.5, 0.0, 0.3]), 30.0
    if name == "top":
        return np.array([0.0, -6.5, 16.5]), np.array([0.0, -0.4, 0.0]), 33.0
    if name == "hero":  # the vehicle up close, hovering above its pad
        az = math.radians(235 + 12 * (f / FPS))
        eye = pf + np.array([0.34 * math.cos(az), 0.34 * math.sin(az), 0.13])
        return eye, pf + np.array([0, 0, -0.01]), 50.0
    if name == "intro":
        return np.array([HOME[0] - 6.0, HOME[1] - 8.0, 5.5]), pf + np.array([0, 0, -0.4]), 30.0
    raise KeyError(name)


# (sim or intro/outro) schedule in frames: list of (frame, rig) keys; blends between consecutive keys
fl = lambda t: F_INTRO + 1 + int(round(t * FPS))  # noqa: E731
SCHED = [(1, "intro"), (int(0.2 * F_INTRO), "intro"), (F_INTRO - 10, "hero"), (fl(0.8), "hero"),
         (fl(3.0), "chase"), (fl(6.5), "chase"), (fl(8.5), "orbit"),
         (fl(13.0), "orbit"), (fl(15.0), "wide"), (fl(20.5), "wide"), (fl(22.5), "chase"),
         (F_INTRO + F_FLIGHT + 10, "chase"), (F_INTRO + F_FLIGHT + int(3.2 * FPS), "top"), (F_TOTAL, "top")]


def smoothstep(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def push_out(eye):  # keep the camera out of the pillars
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
    ea, ta, la = rig(ra, f)
    eb, tb, lb = rig(rb, f)
    eye = push_out((1 - wgt) * ea + wgt * eb)
    eye[2] = max(eye[2], 0.35)
    cam.location = eye
    tgt.location = (1 - wgt) * ta + wgt * tb
    cam.data.lens = (1 - wgt) * la + wgt * lb
    cam.keyframe_insert("location", frame=f)
    tgt.keyframe_insert("location", frame=f)
    cam.data.keyframe_insert("lens", frame=f)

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
cy.transparent_max_bounces = 16
sc.render.use_motion_blur = True
sc.render.motion_blur_shutter = 0.3
sc.render.use_persistent_data = True
sc.render.resolution_x, sc.render.resolution_y = args.res
sc.render.resolution_percentage = 100
sc.render.image_settings.file_format = "PNG"
sc.view_settings.view_transform = "AgX"
sc.view_settings.look = "AgX - Medium High Contrast"
sc.view_settings.exposure = 0.0
# gentle bloom on the emissive parts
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
    gl.mix = -0.55
    gl.threshold = 1.2
    gl.size = 7
except AttributeError:  # newer Blender exposes these as node inputs
    pass
cnt.links.new(rl.outputs["Image"], gl.inputs["Image"])
cnt.links.new(gl.outputs["Image"], comp.inputs["Image"])

os.makedirs(args.out, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(args.out, "flight_scene.blend"))
print(f"[blend] frames {F_TOTAL} (intro {F_INTRO}, flight {F_FLIGHT}), fixes {len(FIX_T)}, "
      f"found at steps {first_found}", flush=True)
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
    sc.render.use_overwrite = False  # resumable: frames already on disk are skipped
    sc.render.use_placeholder = True
    bpy.ops.render.render(animation=True)
