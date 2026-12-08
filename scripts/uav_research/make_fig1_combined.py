"""Fig. 1 (combined): (a) one frame rendered by Isaac Sim during a test episode, with the downward detector
footprint and the eight range beams drawn into the frame with the calibrated viewer camera, and (b)-(d) the
schematic panels of the task rules (detect-then-confirm, position fixes, side view with the altitude limit).

The frame comes from record_video.py (fixed viewer camera eye (0, -1.2 A, 1.45 A), look-at (0, 0.08 A, 0.6),
1280 x 720, horizontal field of view 60 deg; the focal length was fitted to the four corners of the drawn area
boundary, residual 1.4 px). The UAV position is read from the frame itself: its ground shadow marker gives x, y
(intersection of the pixel ray with the ground) and the UAV marker gives the altitude. The footprint radius is
altitude x tan(35 deg); the beams stop at the first pillar of the layout (pillars from the logged layout).

    python scripts/uav_research/make_fig1_combined.py --frame <png from the video> --raw <raw npz> --layout 5 \
        --out logs/analysis/fig1_render
"""
import argparse
import json
import math
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--frame", required=True)
ap.add_argument("--raw", default=None, help="raw npz of record_episodes.py (pillar positions of the layout)")
ap.add_argument("--layout", type=int, default=None)
ap.add_argument("--uav_px", type=float, nargs=2, default=(836.0, 310.0), help="centre of the UAV marker (pixels)")
ap.add_argument("--shadow_px", type=float, nargs=2, default=(805.0, 476.0), help="centre of its ground shadow")
ap.add_argument("--crop", type=int, nargs=4, default=(230, 80, 1050, 705), help="x0 y0 x1 y1")
ap.add_argument("--uav_icon", default=None, help="RGBA render of the Crazyflie seen from the viewer direction; replaces the UAV marker")
ap.add_argument("--icon_px", type=float, default=78.0, help="drawn width of the Crazyflie in frame pixels (enlarged)")
ap.add_argument("--state", default=None, help="JSON of record_fig1_frame.py: exact UAV state / pillars, frame of any "
                "resolution with the same camera; the UAV in the frame is already the (enlarged) Crazyflie model")
ap.add_argument("--gap_m", type=float, default=0.0, help="start beams / cone edges this far (m) from the UAV centre, "
                "so that they do not cover an enlarged UAV model rendered in the frame")
ap.add_argument("--uav_label", default="Crazyflie\n(enlarged)", help="label of the UAV in --state mode")
ap.add_argument("--label_dxy", type=float, nargs=2, default=(70.0, -115.0), help="label offset (1280-px units)")
ap.add_argument("--out", required=True)
args = ap.parse_args()
ST = json.load(open(args.state)) if args.state else None

plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
A, FOV, BEAM, R_PIL = 12.0, 35.0, 3.0, 0.3
_W = cv2.imread(args.frame).shape[1]
SC = _W / 1280.0  # the camera model was fitted at 1280 x 720; same camera at any resolution scales by the width
EYE, LOOK, F, CX, CY = (np.array([0, -1.2 * A, 1.45 * A]), np.array([0, 0.08 * A, 0.6]), 1106.58 * SC, 640.0 * SC,
                        360.0 * SC)
fwd = (LOOK - EYE) / np.linalg.norm(LOOK - EYE)
right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
up = np.cross(right, fwd)


def proj(p):
    d = np.atleast_2d(p) - EYE
    return np.c_[CX + F * (d @ right) / (d @ fwd), CY - F * (d @ up) / (d @ fwd)]


def ray(px):
    v = fwd + (px[0] - CX) / F * right - (px[1] - CY) / F * up
    return v / np.linalg.norm(v)


if ST:  # exact simulated state saved with the frame
    uav = np.array(ST["uav_pos_local"], float)
    xy, z = uav[:2], float(uav[2])
else:  # UAV state from the frame
    v = ray(np.array(args.shadow_px) * SC)
    g = EYE + v * (0.02 - EYE[2]) / v[2]
    xy = g[:2]
    zs = np.linspace(0.3, 5.0, 4701)
    z = zs[np.argmin([np.linalg.norm(proj([xy[0], xy[1], zz])[0] - np.array(args.uav_px) * SC) for zz in zs])]
    uav = np.array([xy[0], xy[1], z])
print(f"UAV from frame: x {xy[0]:.2f} m, y {xy[1]:.2f} m, altitude {z:.2f} m, footprint radius "
      f"{z * math.tan(math.radians(FOV)):.2f} m")
pillars = (np.array(ST["pillars_local"], float) if ST else np.load(args.raw, allow_pickle=True)["pillars"][args.layout])

img = cv2.cvtColor(cv2.imread(args.frame), cv2.COLOR_BGR2RGB)
# UAV label: dark text on a light box (white text over the frame would read as hidden text in a PDF text layer)
LABEL_BOX = dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85)
if args.uav_icon:  # remove the blue UAV marker sphere (inpainting) before the Crazyflie is drawn in its place
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 0] > 92) & (hsv[..., 0] < 118) & (hsv[..., 1] > 110) & (hsv[..., 2] > 120)).astype(np.uint8)
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    m &= ((xx - args.uav_px[0]) ** 2 + (yy - args.uav_px[1]) ** 2 < 26 ** 2).astype(np.uint8)
    img = cv2.inpaint(img, cv2.dilate(m, np.ones((5, 5), np.uint8), iterations=2), 6, cv2.INPAINT_TELEA)
x0, y0, x1, y1 = (int(round(c * SC)) for c in args.crop)
img = img[y0:y1, x0:x1]
off = np.array([x0, y0])

fig = plt.figure(figsize=(7.16, 3.3))
ax = fig.add_axes([0.0, 0.13, 0.50, 0.87])
ax.imshow(img)
ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
ax.axis("off")
# detector footprint on the ground
r_fp = z * math.tan(math.radians(FOV))
t = np.linspace(0, 2 * np.pi, 120)
fp = proj(np.c_[uav[0] + r_fp * np.cos(t), uav[1] + r_fp * np.sin(t), np.full_like(t, 0.03)]) - off
ax.fill(fp[:, 0], fp[:, 1], color="#56B4E9", alpha=0.22, lw=0)
ax.plot(fp[:, 0], fp[:, 1], color="#56B4E9", lw=0.9)
# cone edges from the UAV to the footprint (left and right silhouette in the image)
u_px = proj(uav)[0] - off
k_l, k_r = np.argmin(fp[:, 0]), np.argmax(fp[:, 0])
fp3 = np.c_[uav[0] + r_fp * np.cos(t), uav[1] + r_fp * np.sin(t), np.full_like(t, 0.03)]
for k in (k_l, k_r):
    d3 = fp3[k] - uav
    a3 = uav + d3 * min(args.gap_m / np.linalg.norm(d3), 1.0)
    a_px = proj(a3)[0] - off
    ax.plot([a_px[0], fp[k, 0]], [a_px[1], fp[k, 1]], color="#56B4E9", lw=0.6, alpha=0.8)
# eight horizontal range beams, stopped at the first pillar
for k in range(8):
    a = k * math.pi / 4
    d = np.array([math.cos(a), math.sin(a)])
    r = BEAM
    for p in pillars:
        tca = float((p - uav[:2]) @ d)
        d2 = float(((p - uav[:2]) ** 2).sum()) - tca ** 2
        if tca > 0 and d2 <= R_PIL ** 2:
            r = min(r, tca - math.sqrt(R_PIL ** 2 - d2))
    s = np.linspace(min(args.gap_m, r), r, 20)
    seg = proj(np.c_[uav[0] + s * d[0], uav[1] + s * d[1], np.full_like(s, z)]) - off
    ax.plot(seg[:, 0], seg[:, 1], color="#009E73", lw=0.9, alpha=0.95)
if args.uav_icon:
    ic = cv2.imread(args.uav_icon, cv2.IMREAD_UNCHANGED)
    ic = cv2.cvtColor(ic, cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255.0
    ys, xs = np.nonzero(ic[..., 3] > 0.02)
    ic = ic[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    pad = 14
    ic = np.pad(ic, ((pad, pad), (pad, pad), (0, 0)))
    halo = cv2.GaussianBlur(cv2.dilate(ic[..., 3], np.ones((9, 9), np.uint8)), (0, 0), 4) * 0.85
    out = np.zeros_like(ic)
    a = ic[..., 3:4]
    out[..., :3] = ic[..., :3] * a + 1.0 * (1 - a)
    out[..., 3] = np.clip(a[..., 0] + halo * (1 - a[..., 0]), 0, 1)
    w = args.icon_px * out.shape[1] / (out.shape[1] - 2 * pad)
    h = w * out.shape[0] / out.shape[1]
    ax.imshow(out, extent=(u_px[0] - w / 2, u_px[0] + w / 2, u_px[1] + h / 2, u_px[1] - h / 2), zorder=6,
              interpolation="lanczos")
    ax.annotate("Crazyflie\n(enlarged)", xy=(u_px[0] + w * 0.30, u_px[1] - h * 0.30),
                xytext=(u_px[0] + 70, u_px[1] - 115), fontsize=6.2, color="#111111", ha="left", va="center",
                bbox=LABEL_BOX, arrowprops=dict(arrowstyle="-", color="white", lw=0.6), zorder=7)
if ST:
    ax.annotate(args.uav_label, xy=(u_px[0] + 22 * SC, u_px[1] - 12 * SC),
                xytext=(u_px[0] + args.label_dxy[0] * SC, u_px[1] + args.label_dxy[1] * SC), fontsize=6.2,
                color="#111111", ha="left", va="center", bbox=LABEL_BOX, arrowprops=dict(arrowstyle="-", color="white", lw=0.6),
                zorder=7)
ax.set_xlim(0, img.shape[1]); ax.set_ylim(img.shape[0], 0)
ax.set_title("(a) Isaac Sim frame of a test episode (12 m × 12 m area)", fontsize=7.5, pad=3)
handles = ([] if (args.uav_icon or ST) else
           [Line2D([], [], marker="o", ls="", ms=6, mfc="#1f5fd6", mec="none", label="UAV (enlarged marker)")]) + [
           Line2D([], [], marker="o", ls="", ms=5, mfc="#6f97d8", mec="none", label="UAV ground shadow"),
           Line2D([], [], marker="o", ls="", ms=3, mfc="#a9d3f2", mec="none", label="flight path"),
           Line2D([], [], marker="o", ls="", ms=5, mfc="#e8463c", mec="none", label="victim, not yet confirmed"),
           Line2D([], [], marker="o", ls="", ms=5, mfc="#3ccf3c", mec="none", label="victim, confirmed"),
           Line2D([], [], marker="o", ls="", ms=3, mfc="#f2c418", mec="none", label="area boundary"),
           Patch(fc="#cccccc", ec="none", label="pillar (r 0.3 m)"),
           Patch(fc="#56B4E9", alpha=0.35, ec="#56B4E9", label="detector footprint (±35°)"),
           Line2D([], [], color="#009E73", lw=1, label="8 range beams (3 m)")]
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, frameon=False, fontsize=6.2,
          handletextpad=0.4, columnspacing=1.0)

# (b) detect-then-confirm (same as make_arena12_figures.fig_environment)
rng = np.random.default_rng(3)
tt = np.arange(0, 6.01, 0.05)
ax2 = fig.add_axes([0.57, 0.72, 0.42, 0.18])
det = (rng.random(len(tt)) < 0.55) & ((tt > 0.6) & (tt < 4.2))
counted, last = [], -10
for i, ti in enumerate(tt):
    if det[i] and ti - last >= 1.0 and len(counted) < 3:
        counted.append(ti)
        last = ti
ax2.vlines(tt[det], 0, 0.5, color="#999", lw=0.6, label="raw detection (p ≤ 0.8)")
ax2.vlines(counted, 0, 1.0, color="#D55E00", lw=2, label="counted (≥ 1 s apart)")
ax2.vlines(counted[-1], 0, 1.05, color="#009E73", ls="--", lw=1)
ax2.text(counted[-1] + 0.08, 0.72, "confirmed (3rd count)", fontsize=6.5, color="#009E73", va="center")
ax2.set_yticks([]); ax2.set_xlim(0, 6); ax2.set_ylim(0, 1.6)
ax2.set_xlabel("time over a victim (s)", labelpad=1)
ax2.set_title("(b) Detect-then-confirm")
ax2.legend(loc="upper left", fontsize=6, frameon=False, ncol=2)

# (c) position fixes after random 1-3 s gaps, 10 % blackouts of 4-6 s
ax3 = fig.add_axes([0.57, 0.40, 0.42, 0.16])
ts, fixes, black = 0.0, [], []
r2 = np.random.default_rng(7)
while ts < 14:
    gap = r2.uniform(4, 6) if (len(fixes) == 3) else r2.uniform(1, 3)
    if len(fixes) == 3:
        black.append((ts, ts + gap))
    ts += gap
    fixes.append(ts)
fixes = [f for f in fixes if f <= 14]
ax3.vlines(fixes, 0, 1, color="#0072B2", lw=2, label="position fix (±0.1 m)")
for a, b in black:
    ax3.axvspan(a, b, ymax=0.35, color="#E69F00", alpha=0.35, lw=0, label="blackout (10 % of gaps, 4–6 s)")
ax3.set_xlim(0, 14); ax3.set_ylim(0, 1.8); ax3.set_yticks([])
ax3.set_xlabel("time (s)", labelpad=1)
ax3.set_title("(c) Position fixes after random 1–3 s gaps")
ax3.legend(loc="upper center", fontsize=6, frameon=False, ncol=2)

# (d) side view: ceiling and flight-controller altitude limit
ax4 = fig.add_axes([0.57, 0.04, 0.42, 0.17])
ax4.axhline(5.0, color="#D55E00", lw=1.2)
ax4.text(0.2, 5.12, "ceiling 5 m (episode ends)", fontsize=6.5, color="#D55E00", va="bottom")
ax4.axhline(4.9, color="#0072B2", lw=1.0, ls="--")
ax4.text(0.2, 4.78, "altitude limit 4.9 m (test)", fontsize=6.5, color="#0072B2", va="top")
ax4.fill_between([0, 12], 0, 0.3, color="#999", alpha=0.3, lw=0)
ax4.text(11.8, 0.42, "crash < 0.3 m", fontsize=6.5, color="#666", ha="right")
xx = np.linspace(0, 12, 200)
ax4.plot(xx, 1.5 + 2.6 * (1 - np.exp(-xx / 2.0)) + 0.25 * np.sin(xx * 1.3), color="#0072B2", lw=1, alpha=0.6)
ax4.set_xlim(0, 12); ax4.set_ylim(0, 6.0)
ax4.set_ylabel("altitude (m)"); ax4.set_xticks([])
ax4.set_title("(d) Side view")

os.makedirs(args.out, exist_ok=True)
fig.savefig(os.path.join(args.out, "fig1_combined.pdf"), bbox_inches="tight", dpi=400, metadata={"CreationDate": None})
fig.savefig(os.path.join(args.out, "fig1_combined.png"), bbox_inches="tight", dpi=300)
print("wrote", os.path.join(args.out, "fig1_combined.pdf"))
