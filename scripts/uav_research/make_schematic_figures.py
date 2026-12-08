"""Schematic (non-result) figures of the Arena12 paper:
  fig02_study_design   column width: (a) policy network, (b) study design incl. control cells, (c) interaction definition
  figS_ppo_changes     dual-clip objective for a negative advantage, and the GAE-lambda schedule with its horizon
  figS_isaac_render    three Isaac Sim frames of one episode (from the episode videos)
Usage: python make_schematic_figures.py [--out <figures folder>] [--videos <episodes_videos folder>]
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, GREY, SKY, PINK = "#0072B2", "#D55E00", "#009E73", "#777777", "#56B4E9", "#CC79A7"


def save(fig, out, name):
    fig.savefig(os.path.join(out, f"{name}.pdf"), bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=300, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print(f"  {name}", flush=True)


def box(ax, x, y, w, h, text, fc="white", ec="#333", fs=6.5, lw=0.8, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.06", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, **kw)


def arrow(ax, p, q, color="#333", lw=0.8, style="-|>", ms=6, **kw):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, **kw))


# ------------------------------------------------------------------------------------------------- fig 2
def fig_design(out):
    fig = plt.figure(figsize=(3.5, 4.35))

    # (a) policy network ------------------------------------------------------------------------------
    ax = fig.add_axes([0, 0.655, 1, 0.345])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.0)
    ax.axis("off")
    ax.text(0, 3.85, "(a) Policy network (separate copies for actor and critic)", fontsize=7.5, va="top",
            fontweight="bold")
    box(ax, 0.0, 1.4, 1.35, 1.2, "observation\n23 values", fs=5.2)
    box(ax, 1.75, 1.4, 1.2, 1.2, "linear\n128\n+ ELU", fs=6.2)
    box(ax, 3.35, 0.8, 2.6, 2.4, "", fc="#EAF4FB", ec=BLUE, lw=1.0)
    ax.text(4.65, 3.3, "the core is the only difference", ha="center", va="bottom", fontsize=5.8, color=BLUE)
    cores = ["none (MLP)", "GRU 140", "LSTM 128", "GTrXL 68", "xLSTM 88", "Mamba 120"]
    for i, c in enumerate(cores):
        ax.text(4.65, 2.92 - i * 0.27, c, ha="center", va="center", fontsize=5.8,
                color=GREY if i == 0 else "#111", style="italic" if i == 0 else "normal")
    ax.text(4.65, 1.03, "≈132 k weights each", ha="center", va="center", fontsize=5.5, color=BLUE)
    box(ax, 6.35, 1.4, 1.2, 1.2, "2 × 128\n+ ELU", fs=6.2)
    box(ax, 7.95, 2.1, 2.05, 0.75, "actor\n(3 velocity means)", fs=5.6)
    box(ax, 7.95, 1.15, 2.05, 0.75, "critic\n(value V)", fs=5.6)
    arrow(ax, (1.35, 2.0), (1.75, 2.0))
    arrow(ax, (2.95, 2.0), (3.35, 2.0))
    arrow(ax, (5.95, 2.0), (6.35, 2.0))
    arrow(ax, (7.55, 2.15), (7.95, 2.45))
    arrow(ax, (7.55, 1.85), (7.95, 1.55))
    ax.text(5.0, 0.55, "memory networks 335–342 k parameters, MLP 73 k (actor + critic)", ha="center", fontsize=5.6)
    ax.text(0.0, 0.27, "B = MLP with all three hidden layers widened to 283 (336 k).   "
            "C = MLP + true x, y (25 inputs).", fontsize=5.4, color=PINK)
    ax.text(0.0, 0.0, "D = MLP fed the last 120 observations (6 s, 773 k).   "
            "E = MLP + onboard estimate of x, y (25 inputs).", fontsize=5.4, color=PINK)

    # (b) study design -------------------------------------------------------------------------------
    ax = fig.add_axes([0, 0.255, 1, 0.39])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.5)
    ax.axis("off")
    ax.text(0, 4.45, "(b) Study design (5 seeds per cell)", fontsize=7.5, va="top", fontweight="bold")
    nets = ["MLP", "GRU", "LSTM", "GTrXL", "xLSTM", "Mamba"]
    vers = ["PPO", "dual-\nclip", "GAE-λ\nsched.", "DC-λ"]
    x0, y0, cw, ch = 1.05, 0.85, 0.78, 0.43
    for j, v in enumerate(vers):
        ax.text(x0 + (j + 0.5) * cw, y0 + 6 * ch + 0.08, v, ha="center", va="bottom", fontsize=5.8,
                fontweight="bold" if j in (0, 3) else "normal")
    for i, n in enumerate(nets):
        y = y0 + (5 - i) * ch
        ax.text(x0 - 0.08, y + ch / 2, n, ha="right", va="center", fontsize=6.2)
        for j in range(4):
            fc = "#FCE9DD" if i == 0 else "#EAF4FB"
            if j in (0, 3):
                fc = "#F7C9A9" if i == 0 else "#BBDDF2"
            ax.add_patch(Rectangle((x0 + j * cw, y), cw, ch, fc=fc, ec="white", lw=1.2))
    ax.text(x0 + 2 * cw - 0.15, y0 - 0.08, "24 cells × 5 seeds = 120 policies", ha="center", va="top", fontsize=5.5)
    # control cells
    cx, cwid = 4.5, 5.5
    ax.text(cx, y0 + 6 * ch + 0.08, "control cells (85 policies)", fontsize=5.8, fontweight="bold", va="bottom")
    ctr = [("B", "wide MLP", "PPO and DC-λ", "is the MLP too small?"),
           ("C", "MLP + true x, y", "PPO and DC-λ", "helps any policy that learns?"),
           ("D", "MLP + last 6 s", "PPO and DC-λ", "does a window of observations suffice?"),
           ("E", "MLP + estimated x, y", "PPO and DC-λ", "does an onboard estimator suffice?"),
           ("floor", "all six networks", "PPO and std ≥ 0.5", "is it the exploration noise?"),
           ("floor-lr", "GRU, LSTM", "the floor at PPO's lr", "or the larger step size?"),
           ("cap", "MLP", "DC-λ and std ≤ 1.0", "is the MLP's noise growth the cause?")]
    step = 3.25 / len(ctr)
    for k, (tag, who, how, q) in enumerate(ctr):
        y = y0 + 6 * ch - (k + 1) * step
        ax.add_patch(FancyBboxPatch((cx, y + 0.03), cwid, step - 0.06, boxstyle="round,pad=0.0,rounding_size=0.05",
                                    fc="#F6EEF3", ec=PINK, lw=0.7))
        ax.text(cx + 0.1, y + 0.32, tag, fontsize=5.6, fontweight="bold", color=PINK, va="center")
        ax.text(cx + 1.2, y + 0.32, f"{who} with {how}", fontsize=5.0, va="center")
        ax.text(cx + 1.2, y + 0.13, q, fontsize=4.9, va="center", style="italic", color="#444")
    ax.text(5.0, 0.0, "every policy tested on 46 conditions × 512 episodes (40 in the 12 m area, 6 in 15 m)",
            ha="center", va="bottom", fontsize=5.8)

    # (c) interaction --------------------------------------------------------------------------------
    ax = fig.add_axes([0.0, 0.0, 1, 0.235])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.6)
    ax.axis("off")
    ax.text(0, 2.6, "(c) Interaction", fontsize=7.5, va="top", fontweight="bold")
    # slope sketch
    xa, xb = 0.9, 3.6
    ya_m, yb_m, ya_l, yb_l = 1.2, 2.05, 0.45, 0.55
    ax.plot([xa, xb], [ya_m, yb_m], "-o", color=BLUE, ms=3.5, lw=1.2)
    ax.plot([xa, xb], [ya_l, yb_l], "-o", color=ORANGE, ms=3.5, lw=1.2)
    ax.text(xb + 0.12, yb_m, "memory\nnetwork m", fontsize=5.6, color=BLUE, va="center")
    ax.text(xb + 0.12, yb_l, "MLP", fontsize=5.6, color=ORANGE, va="center")
    for x, t in [(xa, "PPO"), (xb, "DC-λ")]:
        ax.text(x, 0.12, t, ha="center", fontsize=6)
    ax.annotate("", (xa - 0.35, 2.3), (xa - 0.35, 0.25),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#555", mutation_scale=5))
    ax.text(xa - 0.5, 1.25, "success", rotation=90, fontsize=5.6, ha="right", va="center", color="#555")
    # gains as vertical brackets
    for x, y1, y2, col, lab in [(xb + 0.0, ya_m, yb_m, BLUE, "Δ$_m$"), (xb, ya_l, yb_l, ORANGE, "Δ$_{MLP}$")]:
        ax.plot([xb - 0.06, xb - 0.06], [y1, y2], color=col, lw=0.6, ls=":")
        ax.plot([xa, xb - 0.06], [y1, y1], color=col, lw=0.5, ls=":")
    ax.text(xb - 0.15, (ya_m + yb_m) / 2, "Δ$_m$", fontsize=6.2, color=BLUE, ha="right", va="center")
    ax.text(xb - 0.15, (ya_l + yb_l) / 2 + 0.17, "Δ$_{\\mathrm{MLP}}$", fontsize=6.2, color=ORANGE,
            ha="right", va="center")
    # definition
    ax.text(5.35, 1.85, "$\\mathcal{I}_m = \\Delta_m - \\Delta_{\\mathrm{MLP}}$", fontsize=8.5, va="center")
    ax.text(5.35, 1.25, "Δ = change in mean success from PPO to\nDC-λ, over the 5 seeds of each cell", fontsize=5.6,
            va="center")
    ax.text(5.35, 0.55, "primary contrast = mean of $\\mathcal{I}_m$ over the 5\nmemory networks, 95 % Welch interval",
            fontsize=5.6, va="center")
    ax.text(5.35, 0.05, "(schematic, not data)", fontsize=5.2, color=GREY, va="bottom", style="italic")
    save(fig, out, "fig02_study_design")


# ------------------------------------------------------------------------------------------------- fig S: PPO changes
def fig_ppo_changes(out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"wspace": 0.42})
    eps, c, A = 0.2, 1.5, -1.0
    r = np.linspace(0.0, 3.0, 601)
    unclipped = r * A
    clip = np.minimum(r * A, np.clip(r, 1 - eps, 1 + eps) * A)
    dual = np.maximum(clip, c * A)
    a1.plot(r, unclipped, color=GREY, lw=0.9, ls=":", label="unclipped  ρ Â")
    a1.plot(r, clip, color=BLUE, lw=1.6, label="PPO clip  $L^{\\mathrm{CLIP}}$ (ε = 0.2)")
    a1.plot(r, dual, color=ORANGE, lw=1.6, ls="--", label="dual-clip  max($L^{\\mathrm{CLIP}}$, c Â), c = 1.5")
    a1.axvspan(c, 3.0, color=ORANGE, alpha=0.08, lw=0)
    a1.text(2.25, -0.55, "dual-clip: constant,\nno gradient", ha="center", fontsize=6.3, color=ORANGE)
    a1.text(2.65, -2.0, "PPO: loss keeps\ngrowing with ρ", ha="center", va="center", fontsize=6.3, color=BLUE)
    for x in (1 - eps, 1 + eps, c):
        a1.axvline(x, color="#bbb", lw=0.5)
    a1.set_xticks([0, 0.8, 1.2, 1.5, 2, 3])
    a1.set_xlim(0, 3)
    a1.set_ylim(-3.1, 0.1)
    a1.set_xlabel("probability ratio ρ = π$_θ$ / π$_{old}$")
    a1.set_ylabel("per-sample objective (Â = −1)")
    a1.set_title("Dual-clip, negative advantage")
    a1.legend(loc="lower left", frameon=False, fontsize=6)

    it = np.arange(1500)
    gam = 0.99
    lam_s = 0.90 + (0.98 - 0.90) * it / 1499
    a2.plot(it, np.full_like(it, 0.95, dtype=float), color=BLUE, lw=1.6, label="PPO, dual-clip: 0.95")
    a2.plot(it, lam_s, color=ORANGE, lw=1.6, ls="--", label="GAE-λ schedule, DC-λ: 0.90 → 0.98")
    a2.set_xlim(0, 1500)
    a2.set_ylim(0.885, 0.99)
    a2.set_xlabel("training iteration")
    a2.set_ylabel("GAE λ")
    a2.set_title("GAE-λ schedule")
    a2.legend(loc="lower right", frameon=False, fontsize=6)
    h = a2.twinx()
    h.spines["right"].set_visible(True)
    h.set_ylim(a2.get_ylim())
    tl = [0.90, 0.95, 0.98]
    h.set_yticks(tl)
    h.set_yticklabels([f"{1 / (1 - gam * x):.0f}" for x in tl])
    h.set_ylabel("horizon 1/(1 − γλ) (steps)", fontsize=6.5)
    save(fig, out, "figS_ppo_changes")


# ------------------------------------------------------------------------------------------------- fig S: render
def fig_render(out, videos, cond="t_mod06", vid="GRU_dual_clip_lambda_sched", fracs=(0.08, 0.5, 0.97)):
    import cv2
    v = cv2.VideoCapture(os.path.join(videos, cond, "video", f"{vid}.mp4"))
    n = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 1.55), gridspec_kw={"wspace": 0.03})
    for ax, f in zip(axs, fracs):
        v.set(cv2.CAP_PROP_POS_FRAMES, int(f * (n - 1)))
        ok, im = v.read()
        assert ok, f"could not read frame {f} of {vid}"
        im = cv2.cvtColor(im[78:, 150:1130], cv2.COLOR_BGR2RGB)  # drop the text header, trim the sides
        ax.imshow(im)
        ax.axis("off")
    axs[0].set_title("start", fontsize=7)
    axs[1].set_title("mid-episode", fontsize=7)
    axs[2].set_title("end", fontsize=7)
    save(fig, out, "figS_isaac_render")


# ------------------------------------------------------------------------------------------------- fig: concept overview
def _gear(ax, cx, cy, r, teeth=10, color="#3a3f47", z=5):
    from matplotlib.patches import Circle, Polygon
    n = teeth * 4
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / n
    rad = np.where((np.arange(n) // 2) % 2 == 0, r, r * 0.80)
    ax.add_patch(Polygon(np.c_[cx + rad * np.cos(ang), cy + rad * np.sin(ang)], closed=True, fc=color, ec="none",
                         zorder=z, joinstyle="round"))
    ax.add_patch(Circle((cx, cy), r * 0.58, fc="white", ec="none", zorder=z + 0.1))


def _net(ax, x0, y0, color, loop, z=4):
    """small 3-layer network glyph centred at (x0, y0); loop=True adds a recurrent arrow on the middle layer"""
    from matplotlib.patches import Circle
    xs, ns, dy, rr = [x0 - 4.6, x0, x0 + 4.6], [3, 4, 3], 1.75, 0.62
    pts = [[(x, y0 + (k - (n - 1) / 2) * dy) for k in range(n)] for x, n in zip(xs, ns)]
    for a, b in zip(pts[:-1], pts[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#c9ced6", lw=0.45, zorder=z - 1)
    for i, layer in enumerate(pts):
        for p in layer:
            ax.add_patch(Circle(p, rr, fc=color if i == 1 else "white", ec=color, lw=1.0, zorder=z))
    if loop:
        top = pts[1][-1]
        from matplotlib.patches import Arc
        cx, cy, rl = top[0], top[1] + rr + 0.8, 0.85  # self-loop above the top hidden unit
        ax.add_patch(Arc((cx, cy), 2 * rl, 2 * rl, theta1=-55, theta2=235, color=color, lw=1.5, zorder=z + 1))
        e = np.radians(-55)
        ex, ey = cx + rl * np.cos(e), cy + rl * np.sin(e)
        ax.add_patch(FancyArrowPatch((ex + 0.25, ey + 0.35), (ex - 0.05, ey - 0.12), arrowstyle="-|>",
                                     mutation_scale=8, color=color, lw=0, zorder=z + 1))
    return pts


def _curve(ax, p, q, color, lw=2.2, z=2, alpha=1.0):
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    m = (p[0] + q[0]) / 2
    ax.add_patch(PathPatch(Path([p, (m, p[1]), (m, q[1]), q], [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4]),
                           fc="none", ec=color, lw=lw, zorder=z, alpha=alpha, capstyle="round"))


def fig_concept(out, videos, cond="t_mod06", vid="GRU_dual_clip_lambda_sched", frac=0.6):
    import glob
    import cv2
    from matplotlib import font_manager
    from matplotlib.patches import Circle, FancyArrow, Polygon
    for f in glob.glob("/usr/share/fonts/truetype/lato/Lato-*.ttf"):
        font_manager.fontManager.addfont(f)
    with plt.rc_context({"font.family": "Lato"}):
        v = cv2.VideoCapture(os.path.join(videos, cond, "video", f"{vid}.mp4"))
        v.set(cv2.CAP_PROP_POS_FRAMES, int(frac * (int(v.get(cv2.CAP_PROP_FRAME_COUNT)) - 1)))
        ok, im = v.read()
        assert ok
        b, g, r = (im[..., i].astype(int) for i in range(3))
        ys, xs = np.nonzero((b > 200) & (g > 150) & (r < 90))  # the cyan UAV marker
        ux, uy = xs.mean(), ys.mean()
        y_top, x_l, x_r = 78, 150, 1130
        im = cv2.cvtColor(im[y_top:, x_l:x_r], cv2.COLOR_BGR2RGB)
        H, W = im.shape[:2]

        fig = plt.figure(figsize=(7.16, 2.45))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100 * 2.45 / 7.16)
        ax.set_aspect("equal")
        ax.axis("off")
        MEM, MLPC, OK, DARK = "#1f77b4", "#e07b39", "#2a9d61", "#2b2f36"

        # 1. scene ------------------------------------------------------------------------------------------
        sx0, sw = 0.5, 31.5
        sh = sw * H / W
        sy0 = 6.2
        art = ax.imshow(im, extent=(sx0, sx0 + sw, sy0, sy0 + sh), zorder=1)
        clip = FancyBboxPatch((sx0, sy0), sw, sh, boxstyle="round,pad=0,rounding_size=1.6", transform=ax.transData)
        art.set_clip_path(clip)
        px = sx0 + sw * (ux - x_l) / W
        py = sy0 + sh * (1 - (uy - y_top) / H)
        # satellite + intermittent fixes
        sx, sy = sx0 + sw - 3.2, sy0 + sh + 3.6
        ax.add_patch(Polygon([(sx - 0.8, sy), (sx, sy + 0.8), (sx + 0.8, sy), (sx, sy - 0.8)], fc=DARK, zorder=6))
        for s in (-1, 1):
            ax.add_patch(Polygon([(sx + s * 1.0, sy + s * 0.2), (sx + s * 2.8, sy + s * 2.0),
                                  (sx + s * 3.5, sy + s * 1.3), (sx + s * 1.7, sy - s * 0.5)][::s], fc="#6c8ebf",
                                 ec=DARK, lw=0.4, zorder=6))
        t = np.linspace(0, 1, 200)
        lx, ly = sx + (px - sx) * t, sy - 1.2 + (py + 1.0 - sy + 1.2) * t
        for a_, b_ in [(0.05, 0.22), (0.40, 0.50), (0.78, 0.95)]:  # signal only now and then
            sel = (t >= a_) & (t <= b_)
            ax.plot(lx[sel], ly[sel], color="#ffd23f", lw=2.2, solid_capstyle="round", zorder=7)
        ax.add_patch(Circle((px, py), 1.05, fc="none", ec="#ffd23f", lw=1.2, zorder=7))
        ax.text(sx0 + 0.6, sy0 + sh + 3.6, "Search and rescue", fontsize=10, fontweight="bold", color=DARK,
                va="center")
        ax.text(sx0 + 0.6, sy0 - 1.3, "find and confirm hidden victims\nGPS fixes only every 1–6 s",
                fontsize=7.2, color="#555", va="top", linespacing=1.3)

        # 2. networks ---------------------------------------------------------------------------------------
        ym, yl, nx = 23.0, 8.6, 43.5
        ax.add_patch(FancyArrow(33.3, 15.6, 2.6, 0, width=1.5, head_width=3.6, head_length=1.7, fc="#d5d9e0",
                                ec="none", length_includes_head=True))
        pm = _net(ax, nx, ym, MEM, True)
        pl = _net(ax, nx, yl, MLPC, False)
        ax.text(nx, ym + 6.0, "memory networks", ha="center", fontsize=8.5, fontweight="bold", color=MEM)
        ax.text(nx, ym - 4.7, "GRU · LSTM · GTrXL · xLSTM · Mamba", ha="center", fontsize=5.8, color="#666")
        ax.text(nx, yl - 4.6, "MLP (no memory)", ha="center", fontsize=8.5, fontweight="bold", color=MLPC, va="top")

        # 3. same PPO change --------------------------------------------------------------------------------
        gx, gy = 62.0, 15.8
        _curve(ax, (pm[2][1][0] + 0.8, ym), (gx - 3.2, gy + 1.2), MEM)
        _curve(ax, (pl[2][1][0] + 0.8, yl), (gx - 3.2, gy - 1.2), MLPC)
        _gear(ax, gx, gy, 4.6)
        ax.text(gx, gy, "PPO", ha="center", va="center", fontsize=8, fontweight="bold", color=DARK, zorder=7)
        ax.text(gx, gy + 6.4, "same change", ha="center", fontsize=8.5, fontweight="bold", color=DARK)
        ax.text(gx, gy - 6.3, "dual-clip\n+ GAE-λ schedule", ha="center", va="top", fontsize=7.2, color="#555",
                linespacing=1.25)

        # 4. outcome ----------------------------------------------------------------------------------------
        _curve(ax, (gx + 3.4, gy + 1.2), (72.5, ym - 1.0), MEM)
        _curve(ax, (gx + 3.4, gy - 1.2), (72.5, yl), MLPC)
        ax.add_patch(FancyArrow(72.3, ym - 1.0, 9.0, 6.2, width=1.7, head_width=4.2, head_length=2.6, fc=OK,
                                ec="none", length_includes_head=True, zorder=4))
        ax.add_patch(FancyArrow(72.3, yl, 10.0, 0, width=1.7, head_width=4.2, head_length=2.6, fc="#a7adb7",
                                ec="none", length_includes_head=True, zorder=4))
        ax.text(85.0, ym + 3.2, "success ↑", fontsize=10, fontweight="bold", color=OK, va="center")
        ax.text(85.0, ym - 0.4, "+0.08 to +0.28", fontsize=7.5, color=OK, va="center")
        ax.text(85.0, yl + 0.9, "no gain", fontsize=10, fontweight="bold", color="#7d8590", va="center")
        ax.text(85.0, yl - 2.5, "+0.01", fontsize=7.5, color="#7d8590", va="center")
        save(fig, out, "fig_concept")


# ------------------------------------------------------------------------------------------------- fig: process
def _arr(ax, p, q, color, lw=1.4, rad=0.0, ms=8, z=3, ls="-", alpha=1.0):
    ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=ms,
                                 color=color, lw=lw, zorder=z, linestyle=ls, alpha=alpha, shrinkA=0, shrinkB=0))


def _lato():
    import glob
    from matplotlib import font_manager
    for f in glob.glob("/usr/share/fonts/truetype/lato/Lato-*.ttf"):
        font_manager.fontManager.addfont(f)


def _badge(ax, c, r, ring, glow=None, z=6):
    from matplotlib.patches import Circle
    if glow:
        for k, a in [(1.55, 0.10), (1.3, 0.16)]:
            ax.add_patch(Circle(c, r * k, fc=glow, ec="none", alpha=a, zorder=z - 1))
    ax.add_patch(Circle(c, r, fc="white", ec=ring, lw=1.8, zorder=z))


def fig_process(out, render=None, crop=(450, 1750)):
    """Training process: Isaac Sim close-up of the Crazyflie (left) and the PPO cycle around the memory policy (right);
    the two changes (GAE-lambda schedule, dual-clip) glow green on the cycle."""
    from matplotlib.patches import Arc, Circle
    _lato()
    render = render or os.path.join(out, "closeup_renders", "closeup_t15.0_top_back.png")
    MEM, DARK, NEW, GREYT, RING, GPS = "#1f77b4", "#2b2f36", "#2a9d61", "#6b7280", "#b9c1cc", "#ffd23f"
    with plt.rc_context({"font.family": "Lato", "mathtext.fontset": "custom", "mathtext.it": "Lato:italic",
                         "mathtext.rm": "Lato", "mathtext.bf": "Lato:bold"}):
        im = plt.imread(render)[..., :3]
        im = im[:, crop[0]:crop[1]]
        H, W = im.shape[:2]
        FW, FH = 7.16, 2.9
        YT = 100 * FH / FW
        fig = plt.figure(figsize=(FW, FH))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 100)
        ax.set_ylim(0, YT)
        ax.set_aspect("equal")
        ax.axis("off")

        # ---- left: the render, fading into the page ---------------------------------------------------------
        iw = YT * W / H
        art = ax.imshow(im, extent=(0, iw, 0, YT), zorder=1, interpolation="lanczos")
        art.set_clip_path(FancyBboxPatch((0, 0), iw + 5, YT, boxstyle="round,pad=0,rounding_size=2.0",
                                         transform=ax.transData))
        fade = np.ones((2, 256, 4))
        fade[..., 3] = np.clip((np.linspace(0, 1, 256) - 0.35) / 0.65, 0, 1) ** 1.6
        ax.imshow(fade, extent=(iw * 0.62, iw + 0.2, 0, YT), zorder=2, aspect="auto")
        band = np.zeros((256, 2, 4))
        band[..., 3] = (0.7 * np.clip(1 - np.linspace(0, 1, 256), 0, 1) ** 1.3)[:, None]
        art2 = ax.imshow(band, extent=(0, iw, 0, 10.5), zorder=3, aspect="auto", origin="lower")
        art2.set_clip_path(FancyBboxPatch((0, 0), iw + 5, YT, boxstyle="round,pad=0,rounding_size=2.0",
                                          transform=ax.transData))

        def px(x, y):  # render pixel (full image) -> figure units
            return (x - crop[0]) / W * iw, YT * (1 - y / H)

        dx, dy = px(997, 205)
        for k, (rr, al) in enumerate([(2.6, 1.0), (3.9, 0.55), (5.2, 0.22)]):
            ax.add_patch(Arc((dx, dy + 1.4), 2 * rr, 2 * rr, theta1=55, theta2=125, color=GPS, lw=1.8, alpha=al,
                             zorder=4, ls="-" if k == 0 else (0, (2.5, 2.0))))
        ax.text(dx + 4.4, dy + 4.3, "GPS fix\nevery 1–6 s", fontsize=6.6, color=GPS, va="center",
                fontweight="bold", linespacing=1.1, zorder=4)
        vx, vy = px(867, 757)
        ax.text(vx + 2.3, vy, "victim\nconfirmed", fontsize=6.4, color="#c9f2d9", va="center", linespacing=1.1,
                zorder=4)
        ax.text(px(700, 470)[0] - 0.4, px(700, 470)[1], "path so far", fontsize=6.4, color="#cfe9fb", ha="right",
                va="center", style="italic", zorder=4)
        ax.text(1.8, 3.4, "Search and rescue in Isaac Lab", fontsize=9, fontweight="bold", color="white", zorder=4)
        ax.text(1.8, 1.4, "Crazyflie, pillars, hidden victims, 4096 in parallel", fontsize=6.4, color="#d7dbe2",
                zorder=4)

        # ---- right: PPO cycle around the memory policy ------------------------------------------------------
        cx, cy, R, br = 74.5, 19.6, 12.6, 3.7
        st = {"rollout": 180, "adv": 90, "obj": 0, "upd": -90}
        P = {k: (cx + R * np.cos(np.radians(a)), cy + R * np.sin(np.radians(a))) for k, a in st.items()}
        gap = np.degrees(br / R) + 4
        for a0 in (180, 90, 0, -90):  # clockwise arcs between stations
            a1 = a0 - 90
            ax.add_patch(Arc((cx, cy), 2 * R, 2 * R, theta1=a1 + gap, theta2=a0 - gap, color=RING, lw=2.6, zorder=3))
            e = np.radians(a1 + gap)
            t = np.array([np.sin(e), -np.cos(e)])  # clockwise tangent
            tip = np.array([cx + R * np.cos(e), cy + R * np.sin(e)])
            ax.add_patch(FancyArrowPatch(tuple(tip - 1.6 * t), tuple(tip + 0.6 * t), arrowstyle="-|>",
                                         mutation_scale=14, color=RING, lw=0, zorder=3))
        # centre: memory policy
        pts = _net(ax, cx, cy + 0.6, MEM, True, z=5)
        ax.text(cx, cy - 4.9, "memory policy", ha="center", fontsize=8.2, fontweight="bold", color=MEM)
        ax.text(cx, cy - 6.7, "GRU · LSTM · GTrXL · xLSTM · Mamba", ha="center", fontsize=5.0, color=GREYT)
        # rollout station: a trajectory with memory carried along
        _badge(ax, P["rollout"], br, MEM)
        x0, y0 = P["rollout"]
        tx = [x0 - 2.1, x0 - 0.7, x0 + 0.7, x0 + 2.1]
        for i, x in enumerate(tx):
            ax.add_patch(Circle((x, y0), 0.42, fc=MEM, ec="none", zorder=8, alpha=0.45 + 0.18 * i))
        for a, b in zip(tx[:-1], tx[1:]):
            ax.add_patch(FancyArrowPatch((a + 0.45, y0), (b - 0.45, y0), arrowstyle="-|>", mutation_scale=4,
                                         color=MEM, lw=0.8, zorder=8, shrinkA=0, shrinkB=0))
        ax.text(x0 - br - 0.9, y0 - 2.4, "rollout", ha="right", va="center", fontsize=7.6, color=DARK,
                fontweight="bold")
        ax.text(x0 - br - 0.9, y0 - 4.4, "with memory $h$", ha="right", va="center", fontsize=6.2, color=GREYT)
        # advantage station: GAE weights, lambda schedule
        _badge(ax, P["adv"], br, NEW, glow=NEW)
        x0, y0 = P["adv"]
        for lam, col, z in [(0.98, NEW, 8), (0.90, "#9fd8b8", 9)]:
            w = (0.99 * lam) ** np.arange(7)
            for k, wk in enumerate(w):
                ax.add_patch(Rectangle((x0 - 2.35 + k * 0.7, y0 - 1.6), 0.48, 3.2 * wk, fc=col, ec="none",
                                       zorder=z))
        ax.text(x0 + br + 2.0, y0 + 1.2, "GAE-λ schedule", ha="left", va="center", fontsize=7.6, color=NEW,
                fontweight="bold")
        ax.text(x0 + br + 2.0, y0 - 1.0, "0.90 → 0.98", ha="left", va="center", fontsize=6.6, color=NEW)
        # objective station: dual-clip
        _badge(ax, P["obj"], br, NEW, glow=NEW)
        x0, y0 = P["obj"]
        r = np.linspace(0, 3, 200)
        Lc = np.minimum(-r, -np.clip(r, 0.8, 1.2))
        X, Y = x0 - 2.3 + 4.6 * r / 3, y0 + 1.6 + 3.4 * (Lc + 0.8) / 2.2
        ax.plot(X, Y, color=GREYT, lw=0.9, ls=(0, (2, 1.4)), zorder=8)
        ax.plot(X, y0 + 1.6 + 3.4 * (np.maximum(Lc, -1.5) + 0.8) / 2.2, color=NEW, lw=1.8, zorder=9)
        ax.text(x0 + br + 0.9, y0 + 1.0, "dual-clip", ha="left", va="center", fontsize=7.6, color=NEW,
                fontweight="bold")
        ax.text(x0 + br + 0.9, y0 - 1.1, "c = 1.5", ha="left", va="center", fontsize=6.6, color=NEW)
        # update station
        _badge(ax, P["upd"], br, DARK)
        x0, y0 = P["upd"]
        ax.text(x0, y0, "∇θ", ha="center", va="center", fontsize=9, color=DARK, fontweight="bold", zorder=8,
                family="DejaVu Sans")
        ax.text(x0 + br + 1.0, y0, "update", ha="left", va="center", fontsize=7.4, color=DARK, fontweight="bold")

        # ---- link: experience from the vehicle into the rollout --------------------------------------------
        from matplotlib.path import Path
        from matplotlib.patches import PathPatch
        a = (dx + 3.5, dy - 2.0)
        b = (P["rollout"][0] - br - 0.6, P["rollout"][1] + 0.8)
        c1, c2 = (a[0] + 12, a[1] + 1), (b[0] - 10, b[1] + 7)
        tt = np.linspace(0, 1, 22)[:, None]
        pts_ = ((1 - tt) ** 3 * np.array(a) + 3 * (1 - tt) ** 2 * tt * np.array(c1) + 3 * (1 - tt) * tt ** 2 *
                np.array(c2) + tt ** 3 * np.array(b))
        sel = pts_[1:-1]
        for i, (x, y) in enumerate(sel):
            ax.add_patch(Circle((x, y), 0.28 + 0.2 * i / len(sel), fc="#8ec5ee" if x < iw * 0.62 else MEM,
                                ec="none", alpha=0.55 + 0.45 * i / len(sel), zorder=5))
        ax.add_patch(FancyArrowPatch(tuple(pts_[-2]), b, arrowstyle="-|>", mutation_scale=9, color=MEM, lw=0,
                                     zorder=5))
        save(fig, out, "fig_process")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser(
        "logs/analysis/paper_figures"))
    ap.add_argument("--videos", default=os.path.expanduser(
        "logs/analysis/episodes_videos"))
    a = ap.parse_args()
    fig_design(a.out)
    fig_ppo_changes(a.out)
    fig_render(a.out, a.videos)


if __name__ == "__main__":
    main()
