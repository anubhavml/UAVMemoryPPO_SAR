"""Top-down episode maps and animations from record_episodes.py output (no simulation needed).

    python scripts/uav_research/plot_episodes.py logs/analysis/episode_maps

Writes into that folder:
  maps_layout<k>.png/.pdf   one layout, every agent side by side: path (colour = time), detections (orange =
                            within 1 m of a victim, grey x = elsewhere, i.e. false alarm or noisy fix), victims
                            (green = confirmed, red = missed), pillars, how the episode ended
  overview.png              success / end reason of every agent on all recorded layouts
  anim_layout<k>.gif        the same layout animated (every 0.2 s), all agents side by side
Layouts shown: layout 0 (the first random one, no selection) and the two where the agents disagree most.

    python scripts/uav_research/plot_episodes.py <folder> --keep-layouts --maps-only
reuse the layouts in <folder>/layouts.txt and draw only the maps (no animations), as for the paper figures.

    python scripts/uav_research/plot_episodes.py <folder> --indoor [layout ...]
indoor building task: indoor_map_layout<k>.png / indoor_anim_layout<k>.gif with the floor shaded by how often the camera
passed over it (shows re-searching), and indoor_summary.txt (floor seen / re-searched per agent over all layouts).
"""

from __future__ import annotations

import glob
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

ORDER = ["B1_lawnmower", "B2_belief", "mlp_ppo", "mlp_ppo_fs8", "lstm_dualclip_lamsched", "gtrxl_dualclip_lamsched"]
TITLE = {"B1_lawnmower": "B1 lawnmower + confirm", "B2_belief": "B2 belief-map search", "mlp_ppo": "MLP, PPO (no memory)",
         "mlp_ppo_fs8": "MLP, 8 stacked frames", "lstm_dualclip_lamsched": "LSTM, dual-clip + λ-sched.",
         "gtrxl_dualclip_lamsched": "GTrXL, dual-clip + λ-sched."}
# 12 m arena paper: all 6 networks x plain PPO (top row) / dual-clip + lambda-schedule ("both", bottom
# row), each the seed closest to its cell median
# plus the memoryless controls B (parameter-matched MLP) and C (MLP + true position) next to the MLP (2 x 8)
_A12_NETS = [("mlp", "MLP"), ("mlpwide", "MLP wide (B)"), ("mlppos", "MLP + position (C)"), ("gru", "GRU"),
             ("lstm", "LSTM"), ("gtrxl", "GTrXL"), ("xlstm", "xLSTM"), ("mamba", "Mamba")]
ORDER_A12 = [f"{k}_ppo" for k, _ in _A12_NETS] + [f"{k}_both" for k, _ in _A12_NETS]
A12_TITLE = {**{f"{k}_ppo": f"{v}, PPO" for k, v in _A12_NETS},
             **{f"{k}_both": f"{v}, DC-λ" for k, v in _A12_NETS}}  # DC-λ = dual-clip + λ-schedule (paper notation)
# light map colours: pillars in light grey, paths coloured by time with viridis cut to [0.3, 0.92],
# so the dark purple start and the faint yellow end are not used
PILLAR = "#b3b3b3"
PATH_CMAP = ListedColormap(plt.get_cmap("viridis")(np.linspace(0.3, 0.92, 256)), name="viridis_light")
END_COL = {"all found": "#009E73", "collision": "#D55E00", "out of bounds": "#CC79A7", "battery": "#E69F00",
           "time out": "#7f7f7f"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "pdf.fonttype": 42})


def ep_len(d, i):
    return int(np.isfinite(d["pos"][:, i, 0]).sum())


def draw_static(ax, d, i, t_end=None):
    area = float(d["area"])
    h = area / 2
    ax.add_patch(Rectangle((-h, -h), area, area, fill=False, lw=0.8))
    for p in d["pillars"][i]:
        ax.add_patch(Circle(p, 0.3, color=PILLAR))
    ax.scatter(*d["home"][i][:2], marker="s", s=18, color="#0072B2", zorder=4)
    ax.set_xlim(-h - 1.2, h + 1.2)
    ax.set_ylim(-h - 1.2, h + 1.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def victim_colors(d, i, t):
    f = d["found"][min(t, len(d["found"]) - 1), i]
    return ["#009E73" if x else "#D55E00" for x in f]


def panel(ax, d, name, i):
    draw_static(ax, d, i)
    L = ep_len(d, i)
    xy = d["pos"][:L, i, :2]
    seg = np.stack([xy[:-1], xy[1:]], 1)
    lc = LineCollection(seg, cmap=PATH_CMAP, norm=plt.Normalize(0, max(L, 1) * float(d["step_dt"])), lw=1.2)
    lc.set_array(np.arange(L - 1) * float(d["step_dt"]))
    ax.add_collection(lc)
    dt = d["det_xy"][:L, i]
    ok = np.isfinite(dt[:, 0])
    if ok.any():
        dist = np.linalg.norm(dt[ok][:, None, :] - d["victims"][i][None], axis=-1).min(-1)
        near = dist < 1.0
        ax.scatter(dt[ok][near, 0], dt[ok][near, 1], s=3, color="#E69F00", alpha=0.6, lw=0)
        ax.scatter(dt[ok][~near, 0], dt[ok][~near, 1], s=8, marker="x", color="#888", lw=0.6)
    ax.scatter(d["victims"][i][:, 0], d["victims"][i][:, 1], marker="P", s=60, c=victim_colors(d, i, L - 1),
               zorder=5, edgecolors="k", linewidths=0.4)
    end = str(d["end"][i])
    ax.scatter(*xy[-1], marker="X" if end != "all found" else "o", s=40, color=END_COL.get(end, "k"), zorder=6,
               edgecolors="k", linewidths=0.4)
    ax.set_title(f"{TITLE.get(name, name)}\n{end}, {L * float(d['step_dt']):.1f} s", color=END_COL.get(end, "k"))
    return lc


def pick_layouts(data, agents):
    n = data[agents[0]]["victims"].shape[0]
    ok = np.array([[str(data[a]["end"][i]) == "all found" for i in range(n)] for a in agents])
    disagree = np.abs(ok.mean(0) - 0.5)  # 0 = half the agents succeed
    order = [i for i in np.argsort(disagree) if i != 0]
    return [0] + order[:2]


def main(folder, keep_layouts=False, maps_only=False):
    data = {os.path.basename(f)[:-4]: np.load(f, allow_pickle=True) for f in glob.glob(os.path.join(folder, "raw", "*.npz"))}
    order = ORDER_A12 if "gru_both" in data else ORDER
    if order is ORDER_A12:
        TITLE.update(A12_TITLE)
    agents = [a for a in order if a in data]
    lf = os.path.join(folder, "layouts.txt")
    if keep_layouts and os.path.exists(lf):  # keep the layouts chosen earlier (videos were filmed on them)
        layouts = [int(x) for x in open(lf).read().split()]
    else:
        layouts = pick_layouts(data, agents)
        open(lf, "w").write(" ".join(map(str, layouts)) + "\n")

    # overview: end reason per agent and layout
    n = data[agents[0]]["victims"].shape[0]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(agents) + 0.8))
    for r, a in enumerate(agents):
        for i in range(n):
            e = str(data[a]["end"][i])
            ax.add_patch(Rectangle((i, r), 0.92, 0.85, color=END_COL.get(e, "k")))
    ax.set_xlim(0, n)
    ax.set_ylim(0, len(agents))
    ax.set_yticks(np.arange(len(agents)) + 0.42)
    ax.set_yticklabels([TITLE[a] for a in agents])
    ax.set_xticks(np.arange(n) + 0.46)
    ax.set_xticklabels([str(i) for i in range(n)])
    ax.set_xlabel("layout (same 16 layouts for every agent)")
    for e, c in END_COL.items():
        ax.add_patch(Rectangle((0, 0), 0, 0, color=c, label=e))
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.35), frameon=False)
    ax.invert_yaxis()
    ax.set_title("How each episode ended (policies: seed 1 each; baselines: v2 settings)" if order is ORDER else
                 "How each episode ended (each policy: the seed closest to its cell median)")
    fig.savefig(os.path.join(folder, "overview.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    for k, i in enumerate(layouts):
        cols = (len(agents) + 1) // 2
        fig, axes = plt.subplots(2, cols, figsize=(2.4 * cols, 5.4))
        for ax, a in zip(axes.flat, agents):
            lc = panel(ax, data[a], a, i)
        # one shared time scale for all panels, so that the colours and the colour bar are comparable
        t_max = max(ep_len(data[a], i) for a in agents) * float(data[agents[0]]["step_dt"])
        for ax in axes.flat:
            for c in ax.collections:
                if hasattr(c, "set_clim") and c.get_array() is not None and c.get_array().ndim == 1 \
                        and len(c.get_array()) > 50:
                    c.set_clim(0, t_max)
        cb = fig.colorbar(lc, ax=axes, fraction=0.025, pad=0.02)
        cb.set_label("time (s)")
        sel = "first random layout" if i == 0 else "layout where the policies disagree most"
        fig.suptitle(f"Layout {i} ({sel}). Orange dots are detections within 1 m of a victim, gray \u00d7 marks are "
                     "detections elsewhere, and green victims are confirmed", fontsize=7.5)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(folder, f"maps_layout{i}.{ext}"), dpi=250 if ext == "png" else None,
                        bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
        plt.close(fig)
        print(f"  maps_layout{i}", flush=True)
        if maps_only:  # --maps-only: the static maps of the paper, without the animations
            continue

        # animation
        dt = float(data[agents[0]]["step_dt"])
        T = max(ep_len(data[a], i) for a in agents)
        frames = list(range(0, T, 4)) + [T - 1] * 10
        fig, axes = plt.subplots(2, cols, figsize=(2.4 * cols, 5.0))
        arts = []
        for ax, a in zip(axes.flat, agents):
            d = data[a]
            draw_static(ax, d, i)
            trail, = ax.plot([], [], "-", color="#0072B2", lw=1.0)
            fp = Circle((0, 0), 0.1, fc="#56B4E9", alpha=0.3, ec="#0072B2", lw=0.5)
            ax.add_patch(fp)
            uav = ax.scatter([], [], marker="^", s=30, color="#0072B2", zorder=6)
            vic = ax.scatter(d["victims"][i][:, 0], d["victims"][i][:, 1], marker="P", s=55,
                             c=victim_colors(d, i, 0), zorder=5, edgecolors="k", linewidths=0.4)
            det = ax.scatter([], [], s=10, color="#E69F00", zorder=7)
            ax.set_title(TITLE[a])
            arts.append((d, trail, fp, uav, vic, det, ax, TITLE[a]))
        clock = fig.text(0.5, 0.02, "", ha="center", fontsize=9)

        def update(t):
            out = []
            for d, trail, fp, uav, vic, det, ax, base in arts:
                L = ep_len(d, i)
                tt = min(t, L - 1)
                xy = d["pos"][: tt + 1, i, :2]
                trail.set_data(xy[:, 0], xy[:, 1])
                z = float(d["pos"][tt, i, 2])
                fp.center = tuple(xy[-1])
                fp.set_radius(max(z, 0.05) * math.tan(math.radians(float(d["fov_deg"]))))
                uav.set_offsets(xy[-1:])
                vic.set_color(victim_colors(d, i, tt))
                vic.set_edgecolors("k")
                if d["det"][tt, i] and np.isfinite(d["det_xy"][tt, i, 0]):
                    det.set_offsets(d["det_xy"][tt: tt + 1, i])
                else:
                    det.set_offsets(np.empty((0, 2)))
                if t >= L - 1:
                    e = str(d["end"][i])
                    ax.set_title(f"{base}\n{e}", color=END_COL.get(e, "k"))
                out += [trail, fp, uav, vic, det]
            clock.set_text(f"t = {t * dt:5.1f} s   (layout {i}; orange dot = current detection; victim turns green when "
                           f"confirmed)")
            return out

        ani = animation.FuncAnimation(fig, update, frames=frames, blit=False)
        ani.save(os.path.join(folder, f"anim_layout{i}.gif"), writer=animation.PillowWriter(fps=10), dpi=90)
        plt.close(fig)
        print(f"  anim_layout{i}.gif ({len(frames)} frames)", flush=True)

    if order is ORDER_A12: # marks maps drawn with the 2 x 8 layout and DC-λ titles
        open(os.path.join(folder, "plot_version.txt"), "w").write("2x8, DC-λ titles\n")


def coverage_grid(d, i, res=0.05):
    """Per step, the cells seen so far by the camera footprint (radius = altitude x tan(fov))."""
    h = float(d["area"]) / 2
    g = np.arange(-h, h, res) + res / 2
    X, Y = np.meshgrid(g, g)
    L = ep_len(d, i)
    tf = math.tan(math.radians(float(d["fov_deg"])))
    seen = np.zeros((L,) + X.shape, bool)
    cur = np.zeros(X.shape, bool)
    for t in range(L):
        x, y, z = d["pos"][t, i]
        cur |= (X - x) ** 2 + (Y - y) ** 2 <= (max(z, 0.05) * tf) ** 2
        seen[t] = cur
    return seen, (-h, h, -h, h)


def lawnmower_gifs(raw, out, layouts):
    """One GIF per condition folder in `raw` and layout: the recorded agents side by side, with the area the camera
    has already seen shaded, so the sweep pattern and its gaps are visible."""
    os.makedirs(out, exist_ok=True)
    for cond in sorted(os.listdir(raw)):
        cdir = os.path.join(raw, cond)
        if not os.path.isdir(cdir):
            continue
        data = {os.path.basename(f)[:-4]: np.load(f, allow_pickle=True) for f in sorted(glob.glob(f"{cdir}/*.npz"))}
        names = sorted(data, key=lambda a: a != "B1_tuned")
        npil = data[names[0]]["pillars"].shape[1]
        for i in layouts:
            dt = float(data[names[0]]["step_dt"])
            T = max(ep_len(data[a], i) for a in names)
            frames = list(range(0, T, 4)) + [T - 1] * 15
            fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.6))
            axes = np.atleast_1d(axes)
            arts = []
            for ax, a in zip(axes, names):
                d = data[a]
                kv = dict(s.split("=", 1) for s in str(d["spec"]).partition(":")[2].split(",") if s)
                base = (f"{'Tuned' if a == 'B1_tuned' else 'Textbook'} lawnmower: altitude {kv['altitude']} m, "
                        f"lanes {float(kv['lane_spacing']):.1f} m apart")
                seen, ext = coverage_grid(d, i)
                cov = ax.imshow(np.zeros(seen.shape[1:]), extent=ext, origin="lower", cmap="Blues", vmin=0, vmax=3,
                                zorder=0)
                draw_static(ax, d, i)
                trail, = ax.plot([], [], "-", color="#0072B2", lw=1.0)
                fp = Circle((0, 0), 0.1, fc="#56B4E9", alpha=0.35, ec="#0072B2", lw=0.6)
                ax.add_patch(fp)
                uav = ax.scatter([], [], marker="^", s=40, color="#0072B2", zorder=6)
                vic = ax.scatter(d["victims"][i][:, 0], d["victims"][i][:, 1], marker="P", s=70,
                                 c=victim_colors(d, i, 0), zorder=5, edgecolors="k", linewidths=0.4)
                det = ax.scatter([], [], s=14, color="#E69F00", zorder=7)
                ax.set_title(base)
                arts.append((d, seen, cov, trail, fp, uav, vic, det, ax, base))
            clock = fig.text(0.5, 0.01, "", ha="center", fontsize=9)
            fig.suptitle(f"Lawnmower search, 12 m arena, {npil} pillars (layout {i}). Shaded = ground the camera has "
                         "already seen; orange dot = current detection; victim turns green when confirmed", fontsize=8)

            def update(t):
                out_ = []
                for d, seen, cov, trail, fp, uav, vic, det, ax, base in arts:
                    L = ep_len(d, i)
                    tt = min(t, L - 1)
                    xy = d["pos"][: tt + 1, i, :2]
                    cov.set_data(seen[tt].astype(float))
                    trail.set_data(xy[:, 0], xy[:, 1])
                    z = float(d["pos"][tt, i, 2])
                    fp.center = tuple(xy[-1])
                    fp.set_radius(max(z, 0.05) * math.tan(math.radians(float(d["fov_deg"]))))
                    uav.set_offsets(xy[-1:])
                    vic.set_color(victim_colors(d, i, tt))
                    vic.set_edgecolors("k")
                    if d["det"][tt, i] and np.isfinite(d["det_xy"][tt, i, 0]):
                        det.set_offsets(d["det_xy"][tt: tt + 1, i])
                    else:
                        det.set_offsets(np.empty((0, 2)))
                    if t >= L - 1:
                        e = str(d["end"][i])
                        ax.set_title(f"{base}\n{e} after {L * dt:.1f} s, {100 * seen[-1].mean():.0f}% of ground seen",
                                     color=END_COL.get(e, "k"))
                    else:
                        ax.set_title(f"{base}\naltitude {z:.1f} m", color="k")
                    out_ += [cov, trail, fp, uav, vic, det]
                clock.set_text(f"t = {t * dt:5.1f} s")
                return out_

            ani = animation.FuncAnimation(fig, update, frames=frames, blit=False)
            name = f"lawnmower_{cond}_layout{i}.gif"
            ani.save(os.path.join(out, name), writer=animation.PillowWriter(fps=10), dpi=90)
            update(frames[-1])
            fig.savefig(os.path.join(out, name.replace(".gif", ".png")), dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"  {name} ({len(frames)} frames)", flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# Indoor building task (record_episodes.py on Isaac-UAV-SAR-Indoor15-Direct-v0)
# ----------------------------------------------------------------------------------------------------------------------

INDOOR_ORDER = ["mlp_ppo", "lstm_ppo", "mlp_dualclip_lamsched", "lstm_dualclip_lamsched"]
INDOOR_TITLE = {"mlp_ppo": "MLP, PPO (no memory)", "lstm_ppo": "LSTM, PPO",
                "mlp_dualclip_lamsched": "MLP, dual-clip + λ-sched.", "lstm_dualclip_lamsched": "LSTM, dual-clip + λ-sched."}
INDOOR_END = {"battery": "returned home (battery)"}
BOX_STYLE = {0: ("#333333", 1.0, None), 1: ("#555555", 1.0, None), 2: ("#8c564b", 1.0, None),
             3: ("#c49c6b", 0.9, None), 4: ("#e6c88f", 0.55, "//")}


def draw_building(ax, d, i):
    h = float(d["area"]) / 2
    for j in range(d["boxes"].shape[1]):
        if not d["box_on"][i, j]:
            continue
        x0, y0, _, x1, y1, _ = d["boxes"][i, j]
        col, al, hatch = BOX_STYLE[int(d["box_kind"][i, j])]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=col, alpha=al, edgecolor="k", lw=0.3,
                               hatch=hatch, zorder=2))
    for p in d["pillars"][i]:
        if np.isfinite(p[0]):
            ax.add_patch(Circle(p, 0.3, color="#7f7f7f", zorder=2))
    for j in range(2):
        if d["door_on"][i, j]:
            x0, y0, x1, y1 = d["doors"][i, j]
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#2ca02c", alpha=0.9, zorder=2))
    ax.scatter(*d["home"][i][:2], marker="*", s=70, color="#0072B2", zorder=6)
    ax.set_xlim(-h - 0.3, h + 0.3)
    ax.set_ylim(-h - 0.3, h + 0.3)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def search_passes(d, i, res=0.1, away_s=5.0):
    """Per step, how many separate times each floor cell has been searched: a cell counts again only when it comes
    back into the camera footprint (radius = altitude x tan(fov)) after being out of it for at least away_s, so
    hovering and jitter at the footprint edge are not counted as re-searching. Line of sight is not applied (slight
    over-count behind tall objects)."""
    h = float(d["area"]) / 2
    g = np.arange(-h, h, res) + res / 2
    X, Y = np.meshgrid(g, g)
    L = ep_len(d, i)
    tf = math.tan(math.radians(float(d["fov_deg"])))
    gap = int(round(away_s / float(d["step_dt"])))
    passes = np.zeros((L,) + X.shape, np.int16)
    cur = np.zeros(X.shape, np.int16)
    last_in = np.full(X.shape, -10**9, np.int64)
    for t in range(L):
        x, y, z = d["pos"][t, i]
        inside = (X - x) ** 2 + (Y - y) ** 2 <= (max(z, 0.05) * tf) ** 2
        cur += (inside & (t - last_in > gap)).astype(np.int16)
        last_in[inside] = t
        passes[t] = cur
    return passes, (-h, h, -h, h)


def draw_victims(ax, d, i, t):
    f = d["found"][min(t, len(d["found"]) - 1), i]
    arts = []
    for v in range(d["victim_pts"].shape[1]):
        a, b = d["victim_pts"][i, v]
        col = "#009E73" if f[v] else "#D55E00"
        ln, = ax.plot([a[0], b[0]], [a[1], b[1]], "-", color=col, lw=3.2, solid_capstyle="round", zorder=5)
        arts.append(ln)
        if d["under_table"][i, v]:  # partly under a table: black ring on the hidden point
            ax.scatter(*a, s=40, facecolors="none", edgecolors="k", linewidths=1.0, zorder=6)
    return arts


def indoor_stats(d, i):
    """Rooms entered / rooms in the building, and found / present for under-table victims and other-room victims."""
    f = d["found"][ep_len(d, i) - 1, i]
    ut, other = d["under_table"][i], d["victim_room"][i] > 0
    return dict(rooms=int(d["rooms"][i].sum()), n_rooms=int(d["n_rooms"][i]), ut_found=int((f & ut).sum()),
                ut=int(ut.sum()), other_found=int((f & other).sum()), other=int(other.sum()))


def indoor_main(folder, layouts=None):
    from matplotlib.colors import ListedColormap

    data = {os.path.basename(f)[:-4]: np.load(f, allow_pickle=True) for f in glob.glob(os.path.join(folder, "raw", "*.npz"))}
    agents = [a for a in INDOOR_ORDER if a in data] + sorted(a for a in data if a not in INDOOR_ORDER)
    n = data[agents[0]]["victims"].shape[0]
    dt = float(data[agents[0]]["step_dt"])
    cmap = ListedColormap(["#ffffff", "#9ecae1", "#fdae6b", "#e6550d"])  # not seen, once, twice, 3+ times

    # summary over every recorded layout: how much of the floor each agent saw, and how much of it more than once
    rows = []
    for a in agents:
        d = data[a]
        seen, again, ok, st = [], [], [], []
        for i in range(n):
            P = search_passes(d, i)[0][-1]
            seen.append((P >= 1).mean())
            again.append((P >= 2).sum() / max((P >= 1).sum(), 1))
            ok.append(str(d["end"][i]) == "all found")
            st.append(indoor_stats(d, i))
        all_rooms = np.mean([x["rooms"] == x["n_rooms"] for x in st])
        rooms_frac = np.mean([x["rooms"] / x["n_rooms"] for x in st])
        ut = sum(x["ut_found"] for x in st) / max(sum(x["ut"] for x in st), 1)
        oth = sum(x["other_found"] for x in st) / max(sum(x["other"] for x in st), 1)
        rows.append((a, np.mean(ok), np.mean(seen), np.mean(again), rooms_frac, all_rooms, oth, ut))
    head = ["success", "floor seen", "re-searched", "rooms entered", "all rooms", "found other rooms",
            "found under tables"]
    lines = [f"{'agent':28s} " + " ".join(f"{h:>18s}" for h in head)]
    lines += [f"{INDOOR_TITLE.get(r[0], r[0]):28s} " + " ".join(f"{x:18.2f}" for x in r[1:]) for r in rows]
    note = (f"{n} layouts, same for every agent; first episode each; floor seen = cells that entered the camera "
            "footprint at least once; re-searched = share of the seen floor that came back into it after 5 s or more "
            "away (line of sight not applied); rooms entered = mean share of the building's rooms entered; all rooms = "
            "share of episodes entering every room; found other rooms / under tables = share of those victims found")
    open(os.path.join(folder, "indoor_summary.txt"), "w").write(note + "\n" + "\n".join(lines) + "\n")
    print(note + "\n" + "\n".join(lines), flush=True)

    if layouts is None:  # layout 0, then the two where the agents' success differs most
        ok = np.array([[str(data[a]["end"][i]) == "all found" for i in range(n)] for a in agents])
        spread = ok.max(0).astype(int) - ok.min(0).astype(int)
        layouts = [0] + [int(i) for i in np.argsort(-spread, kind="stable") if i != 0][:2]

    for i in layouts:
        P = {a: search_passes(data[a], i) for a in agents}
        T = max(ep_len(data[a], i) for a in agents)
        cols = len(agents)
        # final map
        fig, axes = plt.subplots(1, cols, figsize=(3.9 * cols, 4.4))
        for ax, a in zip(np.atleast_1d(axes), agents):
            d = data[a]
            passes, ext = P[a]
            ax.imshow(np.clip(passes[-1], 0, 3), extent=ext, origin="lower", cmap=cmap, vmin=0, vmax=3, zorder=0)
            draw_building(ax, d, i)
            L = ep_len(d, i)
            xy = d["pos"][:L, i, :2]
            ax.plot(xy[:, 0], xy[:, 1], "-", color="#0072B2", lw=0.6, alpha=0.8, zorder=3)
            draw_victims(ax, d, i, L - 1)
            e = str(d["end"][i])
            x = indoor_stats(d, i)
            ax.set_title(f"{INDOOR_TITLE.get(a, a)}\n{INDOOR_END.get(e, e)} after {L * dt:.0f} s\nfloor seen "
                         f"{100 * (passes[-1] >= 1).mean():.0f}%, of it re-searched "
                         f"{100 * (passes[-1] >= 2).sum() / max((passes[-1] >= 1).sum(), 1):.0f}%\n"
                         f"rooms entered {x['rooms']}/{x['n_rooms']}; under-table victims found {x['ut_found']}/{x['ut']}",
                         color=END_COL.get(e, "k"), fontsize=7)
        fig.suptitle(f"Layout {i}. Floor shading = how often the camera searched it (blue once; orange twice, red 3+ "
                     "times, counted after 5 s away). Victims: green = confirmed, red = missed; black ring = part hidden "
                     "under a table. Star = start; green bars = doors", fontsize=8)
        fig.savefig(os.path.join(folder, f"indoor_map_layout{i}.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)
        # animation (every 0.4 s)
        frames = list(range(0, T, 8)) + [T - 1] * 12
        fig, axes = plt.subplots(1, cols, figsize=(3.6 * cols, 4.2))
        arts = []
        for ax, a in zip(np.atleast_1d(axes), agents):
            d = data[a]
            passes, ext = P[a]
            im = ax.imshow(np.zeros(passes.shape[1:]), extent=ext, origin="lower", cmap=cmap, vmin=0, vmax=3, zorder=0)
            draw_building(ax, d, i)
            trail, = ax.plot([], [], "-", color="#0072B2", lw=0.8, zorder=3)
            fp = Circle((0, 0), 0.1, fc="#56B4E9", alpha=0.35, ec="#0072B2", lw=0.5, zorder=4)
            ax.add_patch(fp)
            uav = ax.scatter([], [], marker="^", s=30, color="#0072B2", zorder=7)
            vics = draw_victims(ax, d, i, 0)
            ax.set_title(INDOOR_TITLE.get(a, a), fontsize=8)
            arts.append((a, d, passes, im, trail, fp, uav, vics, ax))
        clock = fig.text(0.5, 0.01, "", ha="center", fontsize=9)

        def update(t):
            out = []
            for a, d, passes, im, trail, fp, uav, vics, ax in arts:
                L = ep_len(d, i)
                tt = min(t, L - 1)
                im.set_data(np.clip(passes[tt], 0, 3))
                xy = d["pos"][: tt + 1, i, :2]
                trail.set_data(xy[:, 0], xy[:, 1])
                z = float(d["pos"][tt, i, 2])
                fp.center = tuple(xy[-1])
                fp.set_radius(max(z, 0.05) * math.tan(math.radians(float(d["fov_deg"]))))
                uav.set_offsets(xy[-1:])
                f = d["found"][tt, i]
                for v, ln in enumerate(vics):
                    ln.set_color("#009E73" if f[v] else "#D55E00")
                if t >= L - 1:
                    e = str(d["end"][i])
                    ax.set_title(f"{INDOOR_TITLE.get(a, a)}\n{INDOOR_END.get(e, e)}", color=END_COL.get(e, "k"), fontsize=8)
                out += [im, trail, fp, uav, *vics]
            clock.set_text(f"t = {t * dt:5.1f} s   (layout {i}; shading: blue = searched once, orange = twice, "
                           f"red = 3+ times)")
            return out

        ani = animation.FuncAnimation(fig, update, frames=frames, blit=False)
        ani.save(os.path.join(folder, f"indoor_anim_layout{i}.gif"), writer=animation.PillowWriter(fps=12), dpi=80)
        plt.close(fig)
        print(f"  indoor_map_layout{i}.png, indoor_anim_layout{i}.gif ({len(frames)} frames)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "--indoor":
        # plot_episodes.py <folder> --indoor [layout ...]: maps, GIFs and indoor_summary.txt from <folder>/raw/*.npz
        indoor_main(sys.argv[1], [int(x) for x in sys.argv[3:]] or None)
    elif len(sys.argv) > 2 and sys.argv[2] == "--lawnmower":
        # plot_episodes.py <folder> --lawnmower [layout ...]: GIFs from <folder>/raw_lawnmower/<condition>/*.npz
        lawnmower_gifs(os.path.join(sys.argv[1], "raw_lawnmower"), sys.argv[1], [int(x) for x in sys.argv[3:]] or [0])
    else:
        # plot_episodes.py <folder> [--keep-layouts] [--maps-only]
        main(sys.argv[1], keep_layouts="--keep-layouts" in sys.argv, maps_only="--maps-only" in sys.argv)
