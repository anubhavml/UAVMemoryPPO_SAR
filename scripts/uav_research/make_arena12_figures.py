"""Figures and tables for the 12 m arena paper (memory networks x PPO modification), from logged data only.

Main results = the test with the flight-controller altitude limit (limit 4.9 m below the 5 m ceiling, gain 2/s),
applied identically to every policy at test time (logs/eval/test_main). Test seed 6, 512 layouts
per test, 46 conditions = 14 standard missions (training battery / mission length) + 26 long missions (12 m arena)
+ 6 conditions in a 15 m arena. 6 networks x {PPO, dual-clip + lambda-schedule ("both")} x seeds 1-5.
Classical baselines are not shown (not part of this paper).

Statistics: rliable (Agarwal et al. 2021) IQM / mean with 95% stratified-bootstrap CIs (runs resampled within each
condition), probability of improvement and performance profiles; the interaction
I = [S(mem, both) - S(mem, PPO)] - [S(MLP, both) - S(MLP, PPO)] with 95% Welch t intervals over the seeds of the four cells
(Welch t intervals over seeds; see welch()), where a run's score S is its mean success over the condition set.

Output: logs/analysis/arena12_paper_figures/ (PDF + 300 dpi PNG per figure, tables.tex, tables_*.csv,
CAPTIONS.md).

    python scripts/uav_research/make_arena12_figures.py
"""

from __future__ import annotations

import csv
import datetime as dt
import glob
import math
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from evaluate_conditions import ARENA15_CONDITIONS, TIER_CONDITIONS, TIER_SPECS, _TIER_TAG  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LOGS = os.path.join(ROOT, "logs", "rsl_rl")
GRID = os.path.join(ROOT, "logs", "eval", "test_without_limit")
LIMIT = os.path.join(ROOT, "logs", "eval", "test_main")
NETS = ["mlp", "gru", "lstm", "gtrxl", "xlstm", "mamba"]
MEMS = NETS[1:]
NAME = {"mlp": "MLP", "gru": "GRU", "lstm": "LSTM", "gtrxl": "GTrXL", "xlstm": "xLSTM", "mamba": "Mamba"}
VERS = ["ppo", "dualclip_lamsched"]
ALLV = ["ppo", "dualclip", "lamsched", "dualclip_lamsched"]
VNAME = {"ppo": "PPO", "dualclip": "dual-clip", "lamsched": "GAE-λ schedule", "dualclip_lamsched": "dual-clip + GAE-λ schedule"}
COL = {"mlp": "#7f7f7f", "gru": "#E69F00", "lstm": "#0072B2", "gtrxl": "#D55E00", "xlstm": "#CC79A7",
       "mamba": "#009E73"}  # Okabe-Ito
STD = [c for c, v in TIER_CONDITIONS.items() if v.get("battery_endurance_s", 50.0) == 50.0]
LONG = [c for c, v in TIER_CONDITIONS.items() if v.get("battery_endurance_s", 50.0) != 50.0]
A15 = list(ARENA15_CONDITIONS)
ALL = STD + LONG + A15
SETS = {"m12": ("12 m area, all (40)", STD + LONG), "std": ("Standard missions (14)", STD),
        "long": ("Long missions, 12 m (26)", LONG),
        "a15": ("15 m area (6)", A15), "all": ("All 46 conditions", ALL)}
SCOL = {"m12": "#7f7f7f", "std": "#000000", "long": "#0072B2", "a15": "#D55E00", "all": "#555555"}
REPS = 2000
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
CAPS = []


def save(fig, out, name, caption):
    fig.savefig(os.path.join(out, f"{name}.pdf"), bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=300, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    CAPS.append(f"## {name}\n\n{caption}\n")
    print(f"  {name}", flush=True)


# ------------------------------------------------------------------------------------------------- data
def load(folder, key="cell"):
    """d[(cell, condition)] = {seed: row}; cell = '<net>_<version>' (controls: '<net>_<version>_<tag>')"""
    d = defaultdict(dict)
    for f in glob.glob(os.path.join(folder, "*", "*.csv")):
        if os.path.basename(f) in ("baselines.csv",):
            continue
        for r in csv.DictReader(open(f)):
            d[(r[key], r["condition"])][int(r["seed"])] = r
    return d


D = {"limiter": load(os.path.join(LIMIT, "testseed6")), "original": load(os.path.join(GRID, "testseed6")),
     "controls": load(os.path.join(GRID, "testseed6_controls"))}


def mat(src, cell, conds, m="success_rate"):
    """[5 seeds, len(conds)] score matrix"""
    return np.array([[float(D[src][(cell, c)][s][m]) for c in conds] for s in range(1, 6)])


def have(src, cell, conds):
    return all((cell, c) in D[src] and len(D[src][(cell, c)]) == 5 for c in conds)


def runs(src, cell, conds, m="success_rate"):
    return mat(src, cell, conds, m).mean(1)


def welch(groups, weights):
    """Welch-Satterthwaite t interval for sum_i w_i * mean(group_i) (independent groups of seed-level scores).

    Returns (estimate, lo, hi, p two-sided). With 5 seeds per cell this is wider and better calibrated than a
    percentile bootstrap, which is why every interaction / gain interval in the paper uses it."""
    from scipy import stats
    est = sum(w * g.mean() for g, w in zip(groups, weights))
    terms = [w * w * g.var(ddof=1) / len(g) for g, w in zip(groups, weights)]
    se = np.sqrt(sum(terms))
    if se == 0:
        return est, est, est, 0.0
    df = sum(terms) ** 2 / sum(t * t / (len(g) - 1) for t, g in zip(terms, groups) if t > 0)
    q = stats.t.ppf(0.975, df)
    p = 2 * stats.t.sf(abs(est) / se, df)
    return est, est - q * se, est + q * se, p


def inter_ci(src, mem, conds, vers=("ppo", "dualclip_lamsched"), rng=None, with_p=False):
    """interaction I = [S(mem, v1) - S(mem, v0)] - [S(MLP, v1) - S(MLP, v0)], Welch 95% interval over seeds"""
    cells = [runs(src, f"{mem}_{vers[1]}", conds), runs(src, f"{mem}_{vers[0]}", conds),
             runs(src, f"mlp_{vers[1]}", conds), runs(src, f"mlp_{vers[0]}", conds)]
    est, lo, hi, p = welch(cells, [1, -1, -1, 1])
    return (est, lo, hi, p) if with_p else (est, lo, hi)


def mean_ci(r):
    """Welch (one-sample t) 95% interval of a cell mean over seeds"""
    _, lo, hi, _ = welch([r], [1])
    return lo, hi


def legend_below(ax, ncol=3, dy=-0.2, **kw):
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, dy), ncol=ncol, **kw)


def legend_top(fig, ax, ncol=6, y=1.02, **kw):
    h, l_ = ax.get_legend_handles_labels()
    fig.legend(h, l_, frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, **kw)


# ------------------------------------------------------------------------------------------------- fig 1
def fig_environment(out):
    rng = np.random.default_rng(3)
    fig = plt.figure(figsize=(7.16, 3.3))
    ax = fig.add_axes([0.0, 0.0, 0.44, 1.0])
    ax.add_patch(Rectangle((-6, -6), 12, 12, fill=False, lw=1.2))
    ax.add_patch(Rectangle((-7, -7), 14, 14, fill=False, lw=0.8, ls=":", ec="#888"))
    ax.text(0, 6.45, "episode ends beyond 7 m (dotted)", ha="center", va="center", fontsize=6.5, color="#666")
    pil = np.array([[-2.5, 1.0], [3.0, -1.5], [1.5, 3.5], [-4.0, -2.0]])
    vic = np.array([[-3.5, 3.8], [4.2, 2.3], [0.8, -3.2]])
    for p in pil:
        ax.add_patch(Circle(p, 0.3, color="#555"))
    ax.scatter(vic[:, 0], vic[:, 1], marker="P", s=70, color="#D55E00", zorder=5, label="victim (hidden)")
    ax.scatter(0, -5, marker="s", s=40, color="#0072B2", zorder=5, label="home / start")
    path = np.array([[0, -5], [-1.5, -3.5], [-2.0, -0.5], [-0.5, 1.0], [-1.8, 2.4]])
    ax.plot(path[:, 0], path[:, 1], "-", color="#0072B2", lw=1.2, alpha=0.8)
    d = path[-1]
    ax.add_patch(Circle(d, 1.5 * math.tan(math.radians(35)), fc="#56B4E9", ec="#0072B2", alpha=0.25, lw=0.8))
    for k in range(8):  # beams stop at the first pillar they hit, like the simulated range sensor
        a = k * math.pi / 4
        u = np.array([math.cos(a), math.sin(a)])
        r = 3.0
        for p in pil:
            tca = float((p - d) @ u)
            d2 = float(((p - d) ** 2).sum()) - tca**2
            if tca > 0 and d2 <= 0.09:
                r = min(r, tca - math.sqrt(0.09 - d2))
        ax.plot([d[0], d[0] + r * u[0]], [d[1], d[1] + r * u[1]], color="#009E73", lw=0.6, alpha=0.7)
        if r < 3.0:
            ax.scatter(*(d + r * u), s=8, color="#009E73", zorder=6)
    ax.scatter(*d, marker="^", s=50, color="#0072B2", zorder=6, label="UAV")
    ax.plot([], [], color="#009E73", lw=0.8, label="8 range beams (3 m)")
    ax.add_patch(Circle((99, 99), 1, fc="#56B4E9", alpha=0.25, label="detector footprint (±35°)"))
    ax.add_patch(Circle((99, 99), 1, color="#555", label="pillar (r 0.3 m)"))
    ax.set_xlim(-7.3, 7.3)
    ax.set_ylim(-7.3, 7.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, 0.0), ncol=3, frameon=False, fontsize=6.5)
    ax.set_title("12 m × 12 m search area (one random layout)")

    # detect-then-confirm
    t = np.arange(0, 6.01, 0.05)
    ax2 = fig.add_axes([0.52, 0.72, 0.46, 0.18])
    det = (rng.random(len(t)) < 0.55) & ((t > 0.6) & (t < 4.2))
    counted, last = [], -10
    for i, ti in enumerate(t):
        if det[i] and ti - last >= 1.0 and len(counted) < 3:
            counted.append(ti)
            last = ti
    ax2.vlines(t[det], 0, 0.5, color="#999", lw=0.6, label="raw detection (p ≤ 0.8)")
    ax2.vlines(counted, 0, 1.0, color="#D55E00", lw=2, label="counted (≥ 1 s apart)")
    ax2.vlines(counted[-1], 0, 1.05, color="#009E73", ls="--", lw=1)
    ax2.text(counted[-1] + 0.08, 0.72, "confirmed (3rd count)", fontsize=6.5, color="#009E73", va="center")
    ax2.set_yticks([])
    ax2.set_xlim(0, 6)
    ax2.set_ylim(0, 1.6)
    ax2.set_xlabel("time over a victim (s)", labelpad=1)
    ax2.set_title("Detect-then-confirm")
    ax2.legend(loc="upper left", fontsize=6, frameon=False, ncol=2)

    # localisation schedule: fixes after random 1-3 s gaps, 10 % blackouts of 4-6 s
    ax3 = fig.add_axes([0.52, 0.40, 0.46, 0.16])
    tt, fixes, black = 0.0, [], []
    r2 = np.random.default_rng(7)
    while tt < 14:
        gap = r2.uniform(4, 6) if (len(fixes) == 3) else r2.uniform(1, 3)
        if len(fixes) == 3:
            black.append((tt, tt + gap))
        tt += gap
        fixes.append(tt)
    fixes = [f for f in fixes if f <= 14]
    ax3.vlines(fixes, 0, 1, color="#0072B2", lw=2, label="position fix (±0.1 m)")
    for a, b in black:
        ax3.axvspan(a, b, ymax=0.35, color="#E69F00", alpha=0.35, lw=0, label="blackout (10 % of gaps, 4–6 s)")
    ax3.set_xlim(0, 14)
    ax3.set_ylim(0, 1.8)
    ax3.set_yticks([])
    ax3.set_xlabel("time (s)", labelpad=1)
    ax3.set_title("Position fixes after random 1–3 s gaps")
    ax3.legend(loc="upper center", fontsize=6, frameon=False, ncol=2)

    # side view: ceiling and flight-controller altitude limit
    ax4 = fig.add_axes([0.52, 0.04, 0.46, 0.17])  # lower and shorter so its title clears the time axis above
    ax4.axhline(5.0, color="#D55E00", lw=1.2)
    ax4.text(0.2, 5.12, "ceiling 5 m (episode ends)", fontsize=6.5, color="#D55E00", va="bottom")
    ax4.axhline(4.9, color="#0072B2", lw=1.0, ls="--")
    ax4.text(0.2, 4.78, "altitude limit 4.9 m (test)", fontsize=6.5, color="#0072B2", va="top")
    ax4.fill_between([0, 12], 0, 0.3, color="#999", alpha=0.3, lw=0)
    ax4.text(11.8, 0.42, "crash < 0.3 m", fontsize=6.5, color="#666", ha="right")
    x = np.linspace(0, 12, 200)
    ax4.plot(x, 1.5 + 2.6 * (1 - np.exp(-x / 2.0)) + 0.25 * np.sin(x * 1.3), color="#0072B2", lw=1, alpha=0.6)
    ax4.set_xlim(0, 12)
    ax4.set_ylim(0, 6.0)
    ax4.set_ylabel("altitude (m)")
    ax4.set_xticks([])
    ax4.set_title("Side view")
    save(fig, out, "fig01_environment",
         "Task. Left: 12 m x 12 m search area with randomly placed pillars and hidden victims; the UAV starts near "
         "home, observes a downward detector footprint (+-35 deg) and 8 horizontal range beams (3 m). Right, top: a victim "
         "counts as found after three true detections at least 1 s apart. Middle: absolute position fixes arrive only "
         "after random 1-3 s gaps (10 % of gaps are 4-6 s blackouts); in between the position input is zero, so the "
         "policy must integrate its own motion. Bottom: side view; at test time a standard flight-controller "
         "maximum-altitude limit of 4.9 m (just below the 5 m ceiling) is applied to every policy.")


# ------------------------------------------------------------------------------------------------- TensorBoard
def load_tb(out):
    cache = os.path.join(out, "_tb_cache.npz")
    if os.path.exists(cache):
        return np.load(cache, allow_pickle=True)["tb"].item()
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    tb = defaultdict(lambda: defaultdict(list))
    exps = [f"{n}_{v}" for n in NETS for v in ALLV] + ["gru_ppo_floor05", "lstm_ppo_floor05", "mlp_ppo_floor05"]
    for e in exps:
        for d in sorted(glob.glob(os.path.join(LOGS, f"sar_arena12_{e}", "*_s[1-5]"))):
            byt = defaultdict(dict)  # resumed runs: earlier parts sit in _resumed_parts; merge all by step
            seed = d.rsplit("_s", 1)[1]
            parts = sorted(glob.glob(os.path.join(LOGS, "_resumed_parts", f"sar_arena12_{e}", f"*{e}_s{seed}*")))
            evs = [ev for p_ in parts + [d] for ev in sorted(glob.glob(os.path.join(p_, "events.out.tfevents.*")))]
            for ev in evs:
                ea = EventAccumulator(ev, size_guidance={"scalars": 0})
                ea.Reload()
                for tag in ("Metrics/success_rate", "Policy/mean_noise_std", "Model/num_params_actor_critic",
                            "Model/num_params_actor", "Loss/learning_rate"):
                    if tag in ea.Tags()["scalars"]:
                        byt[tag].update({x.step: x.value for x in ea.Scalars(tag)})
            for tag, v in byt.items():
                arr = np.full(max(v) + 1, np.nan)
                for k, x in v.items():
                    arr[k] = x
                if np.isnan(arr).any():
                    print(f"    note {os.path.basename(d)} {tag}: {int(np.isnan(arr).sum())} missing steps", flush=True)
                    arr = np.array(__import__("pandas").Series(arr).ffill().bfill())
                tb[e][tag].append(arr)
        print(f"    tb {e}: {len(tb[e]['Metrics/success_rate'])} runs", flush=True)
    tb = {k: dict(v) for k, v in tb.items()}
    np.savez(cache, tb=np.array(tb, dtype=object))
    return tb


def curve(ax, runs_, color, ls, label, k=25, log=False, band=True):
    n = min(len(r) for r in runs_)
    y = np.stack([np.convolve(np.log(r[:n]) if log else r[:n], np.ones(k) / k, mode="valid") for r in runs_])
    x = np.arange(y.shape[1]) + k // 2
    m, h = y.mean(0), 1.96 * y.std(0, ddof=1) / math.sqrt(len(y))
    if log:  # geometric mean and CI computed on the log scale
        ax.plot(x, np.exp(m), ls, color=color, lw=1.1, label=label)
        if band:
            ax.fill_between(x, np.exp(m - h), np.exp(m + h), color=color, alpha=0.18, lw=0)
        return
    ax.plot(x, m, ls, color=color, lw=1.1, label=label)
    ax.fill_between(x, m - h, m + h, color=color, alpha=0.18, lw=0)


def fig_learning(out, tb):
    fig, axes = plt.subplots(1, 6, figsize=(7.16, 1.85), sharey=True)
    for ax, n in zip(axes, NETS):
        for v, ls in (("ppo", "--"), ("dualclip_lamsched", "-")):
            r = tb.get(f"{n}_{v}", {}).get("Metrics/success_rate", [])
            if r:
                curve(ax, r, COL[n], ls, None)
        ax.set_title(NAME[n])
        ax.set_xlabel("iteration")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("training success rate")
    for v, ls in (("ppo", "--"), ("dualclip_lamsched", "-")):
        axes[-1].plot([], [], ls, color="k", lw=1.1, label=VNAME[v] if v == "ppo" else "PPO + " + VNAME[v])
    legend_top(fig, axes[-1], ncol=2)
    save(fig, out, "fig02_learning_curves",
         "Training success rate per iteration (standard mission, 3 victims, 60 s), mean of 5 seeds with 95% CI "
         "(moving average over 25 iterations). Dashed: PPO; solid: PPO with dual-clip and the GAE-lambda schedule "
         "(0.90 to 0.98).")


# ------------------------------------------------------------------------------------------------- rliable
def fig_rliable(out):
    from rliable import library as rly
    from rliable import metrics

    sets = ["std", "long", "a15"]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5), sharey=True)
    rows = []
    for ax, key in zip(axes, sets):
        title, cs = SETS[key]
        score = {f"{n}_{v}": mat("limiter", f"{n}_{v}", cs) for n in NETS for v in VERS}
        agg = lambda x: np.array([metrics.aggregate_iqm(x), metrics.aggregate_mean(x)])  # noqa: E731
        pe, ie = rly.get_interval_estimates(score, agg, reps=REPS, random_state=np.random.RandomState(0))
        for i, n in enumerate(NETS):
            for j, v in enumerate(VERS):
                a = f"{n}_{v}"
                y = i + (0.18 if j else -0.18)
                ax.plot([ie[a][0][0], ie[a][1][0]], [y, y], color=COL[n], lw=2.2, alpha=0.75, solid_capstyle="butt")
                ax.plot(pe[a][0], y, "o", ms=4.2, mec=COL[n], mfc=COL[n] if j else "white", mew=1.1)
                rows.append([title, NAME[n], VNAME[v], pe[a][0], ie[a][0][0], ie[a][1][0], pe[a][1], ie[a][0][1],
                             ie[a][1][1]])
        ax.set_title(title)
        ax.set_xlabel("IQM success rate")
        ax.set_xlim(-0.02, 1.0)
        ax.grid(axis="x", alpha=0.3)
    axes[0].set_yticks(range(len(NETS)))
    axes[0].set_yticklabels([NAME[n] for n in NETS])
    axes[0].invert_yaxis()
    axes[0].plot([], [], "o", mec="k", mfc="white", label="PPO")
    axes[0].plot([], [], "o", mec="k", mfc="k", label="dual-clip + GAE-λ schedule")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, fontsize=7,
               bbox_to_anchor=(0.5, -0.02))
    save(fig, out, "fig03_rliable_iqm",
         "Interquartile mean (IQM) of test success over 5 seeds x the conditions of each set, with 95% "
         "stratified-bootstrap CIs (rliable). Hollow: PPO; filled: PPO with dual-clip and the lambda schedule. "
         "512 test layouts per condition; flight-controller altitude limit 4.9 m for every policy.")
    with open(os.path.join(out, "tables_aggregate.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "network", "version", "iqm", "iqm_lo", "iqm_hi", "mean", "mean_lo", "mean_hi"])
        w.writerows([r[:3] + [f"{x:.4f}" for x in r[3:]] for r in rows])
    return rows


def fig_poi(out):
    from rliable import library as rly
    from rliable import metrics

    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    keys = ["std", "long", "a15"]
    rows = []
    for k_i, key in enumerate(keys):
        title, cs = SETS[key]
        pairs = {n: (mat("limiter", f"{n}_dualclip_lamsched", cs), mat("limiter", f"{n}_ppo", cs)) for n in NETS}
        p, ci = rly.get_interval_estimates(pairs, metrics.probability_of_improvement, reps=REPS,
                                          random_state=np.random.RandomState(0))
        for i, n in enumerate(NETS):
            y = i + (k_i - 1) * 0.24
            pv = float(np.ravel(p[n])[0])
            lo, hi = float(np.ravel(ci[n][0])[0]), float(np.ravel(ci[n][1])[0])
            ax.plot([lo, hi], [y, y], color=SCOL[key], lw=1.6, alpha=0.8)
            ax.plot(pv, y, "o", ms=3.5, color=SCOL[key], label=title if i == 0 else None)
            rows.append([title, NAME[n], pv, lo, hi])
    ax.axvline(0.5, color="k", ls=":", lw=0.8)
    ax.set_xlim(0.2, 1.0)
    ax.set_yticks(range(len(NETS)))
    ax.set_yticklabels([NAME[n] for n in NETS])
    ax.invert_yaxis()
    ax.set_xlabel("P(dual-clip + GAE-λ schedule > PPO)")
    legend_below(ax, ncol=2, dy=-0.2)
    save(fig, out, "fig04_prob_improvement",
         "Probability that a run trained with dual-clip and the lambda schedule scores higher than a PPO run of the "
         "same network on a randomly chosen condition (rliable, 95% stratified-bootstrap CIs; 5 x 5 seed pairs per "
         "condition). 0.5 = no difference.")
    with open(os.path.join(out, "tables_prob_improvement.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "network", "p_improvement", "lo", "hi"])
        w.writerows([r[:2] + [f"{x:.4f}" for x in r[2:]] for r in rows])


def fig_profiles(out):
    from rliable import library as rly

    cs = STD + LONG
    tau = np.linspace(0, 1, 101)
    fig, axes = plt.subplots(1, 6, figsize=(7.16, 1.85), sharey=True)
    for ax, n in zip(axes, NETS):
        score = {v: mat("limiter", f"{n}_{v}", cs) for v in VERS}
        np.random.seed(0)  # create_performance_profile has no random_state argument
        dist, cis = rly.create_performance_profile(score, tau, reps=REPS)
        for v, ls in (("ppo", "--"), ("dualclip_lamsched", "-")):
            ax.plot(tau, dist[v], ls, color=COL[n], lw=1.1)
            ax.fill_between(tau, cis[v][0], cis[v][1], color=COL[n], alpha=0.18, lw=0)
        ax.set_title(NAME[n])
        ax.set_xlabel("success rate τ")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("fraction of runs > τ")
    for v, ls in (("ppo", "--"), ("dualclip_lamsched", "-")):
        axes[-1].plot([], [], ls, color="k", lw=1.1, label=VNAME[v])
    legend_top(fig, axes[-1], ncol=2)
    save(fig, out, "fig05_performance_profiles",
         "Performance profiles (rliable): fraction of (seed, condition) pairs with test success above tau, over all "
         "40 conditions of the 12 m area, with 95% stratified-bootstrap bands. Dashed: PPO; solid: dual-clip + lambda schedule.")


# ------------------------------------------------------------------------------------------------- interaction
def fig_interaction(out):
    # drawn at its printed width (one column, 3.4 in) so that the fonts print at their nominal size
    fig, ax = plt.subplots(figsize=(3.4, 1.95))
    rows = []
    for k_i, key in enumerate(["m12", "std", "long", "a15"]):
        title, cs = SETS[key]
        for i, m in enumerate(MEMS):
            v, lo, hi = inter_ci("limiter", m, cs)
            y = i + (k_i - 1.5) * 0.2
            ax.plot([lo, hi], [y, y], color=SCOL[key], lw=1.6, alpha=0.8)
            ax.plot(v, y, "o", ms=3.5, color=SCOL[key], label=title if i == 0 else None)
            rows.append([title, NAME[m], v, lo, hi])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(MEMS)))
    ax.set_yticklabels([NAME[m] for m in MEMS])
    ax.invert_yaxis()
    ax.set_xlabel(r"interaction $\mathcal{I}_m$ vs MLP (success rate)")
    ax.tick_params(labelsize=8)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=2,
              handletextpad=0.2, columnspacing=0.8)
    save(fig, out, "fig06_interaction",
         "Interaction between network memory and the PPO modification: I = [S(memory, both) - S(memory, PPO)] - "
         "[S(MLP, both) - S(MLP, PPO)], i.e. how much more the modification improves each memory network than it "
         "improves the MLP. Points: mean over 5 seeds; bars: 95% Welch t intervals over seeds. I > 0: the modification helps the memory network more than the MLP.")
    with open(os.path.join(out, "tables_interaction.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "network", "I", "lo", "hi"])
        w.writerows([r[:2] + [f"{x:.4f}" for x in r[2:]] for r in rows])
    return rows


def fig_ablation(out):
    """components under the main protocol (altitude limit)"""
    cs = STD + LONG
    # drawn at its printed width (one column, 3.4 in) so that the fonts print at their nominal size
    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    comp = [("dualclip", "#56B4E9"), ("lamsched", "#E69F00"), ("dualclip_lamsched", "#000000")]
    SHORT = {"dualclip": "dual-clip", "lamsched": "GAE-λ schedule", "dualclip_lamsched": "DC-λ"}
    for k_i, (a, c) in enumerate(comp):
        for i, m in enumerate(MEMS):
            if not all(have("limiter", f"{n}_{x}", cs) for n in (m, "mlp") for x in ("ppo", a)):
                continue
            v, lo, hi = inter_ci("limiter", m, cs, vers=("ppo", a))
            y = i + (k_i - 1) * 0.24
            ax.plot([lo, hi], [y, y], color=c, lw=1.6, alpha=0.8)
            ax.plot(v, y, "o", ms=3.5, color=c, label=SHORT[a] if i == 0 else None)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(MEMS)))
    ax.set_yticklabels([NAME[m] for m in MEMS])
    ax.invert_yaxis()
    ax.set_xlabel(r"interaction $\mathcal{I}_m$ vs MLP (success rate)")
    ax.tick_params(labelsize=8)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.45, -0.25), ncol=3,
              handletextpad=0.2, columnspacing=1.0)
    save(fig, out, "fig07_components",
         "Contribution of each component: interaction I for dual-clip alone, the lambda schedule alone and both "
         "together (each vs PPO, relative to the same change for the MLP), 40 conditions of the 12 m area, 5 seeds, 95% "
         "Welch t intervals over seeds; main protocol (altitude limit).")


def fig_mechanism(out, tb):
    # four panels at full text width: noise and learning rate during training, then the noise-floor control
    # split into the floor at the adaptive learning rate (all six networks) and at PPO's learning rate (GRU, LSTM)
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.25), gridspec_kw={"width_ratios": [1, 1, 1.5, 0.55]})
    fig.subplots_adjust(wspace=0.42)
    for ax, tag, ttl, k, band in ((axes[0], "Policy/mean_noise_std", "(a) Action-noise std", 25, True),
                                  (axes[1], "Loss/learning_rate", "(b) Learning rate", 100, False)):
        for n in NETS:
            for v, ls in (("ppo", "--"), ("dualclip_lamsched", "-")):
                r = tb.get(f"{n}_{v}", {}).get(tag, [])
                if r:
                    # the learning rate is noisy, so it is smoothed over 100 iterations and drawn without bands
                    curve(ax, r, COL[n], ls, NAME[n] if (v == "ppo" and k == 25) else None, log=True, k=k, band=band)
        ax.set_xlabel("iteration")
        ax.set_yscale("log")
        ax.set_title(ttl, fontsize=9)
    axes[0].set_ylabel("value (log scale)")
    h, l_ = axes[0].get_legend_handles_labels()
    h = [plt.Line2D([], [], color=hh.get_color(), lw=2) for hh in h]
    h += [plt.Line2D([], [], color="k", ls="--"), plt.Line2D([], [], color="k", ls="-")]
    l_ += ["PPO", "DC-λ"]
    fig.legend(h, l_, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.27, -0.01), ncol=4,
               handlelength=1.8, columnspacing=1.0)
    cs = STD + LONG
    # Control set 2: GTrXL floor and the floor at PPO's learning rate (GRU, LSTM); set 3: xLSTM and Mamba floor
    r2 = os.path.join(ROOT, "logs", "eval", "test_controls_2", "testseed6")
    if "round2" not in D and os.path.isdir(r2):
        D["round2"] = load(r2)
    r3 = os.path.join(ROOT, "logs", "eval", "test_controls_3", "testseed6")
    if "round3" not in D and os.path.isdir(r3):
        D["round3"] = load(r3)
    fsrc = lambda n: {"gtrxl": "round2", "xlstm": "round3", "mamba": "round3"}.get(n, "limiter")  # noqa: E731
    ppo = ("PPO", lambda n: "limiter", "{n}_ppo", "o", "white")
    flo = ("PPO + noise floor 0.5", fsrc, "{n}_ppo_floor05", "s", "white")
    rep = ("floor 0.5 at PPO's learning rate", lambda n: "round2", "{n}_ppo_floor05_lrreplay", "D", "white")
    both = ("DC-λ", lambda n: "limiter", "{n}_dualclip_lamsched", "o", None)

    def marks(ax, nets, items, dx):
        for i, n in enumerate(nets):
            for j, (lab, src_of, pat, mk, fc) in enumerate(items):
                cell, src = pat.format(n=n), src_of(n)
                if src not in D or not have(src, cell, cs):
                    continue
                r = runs(src, cell, cs)
                lo_, hi_ = mean_ci(r)
                x = i + (j - (len(items) - 1) / 2) * dx
                ax.plot([x, x], [lo_, hi_], color=COL[n], lw=1.0)
                ax.plot(x, r.mean(), mk, ms=4.2, mec=COL[n], mfc=fc or COL[n], mew=1.0)
        ax.set_xticks(range(len(nets)))
        ax.set_xticklabels([NAME[n] for n in nets], fontsize=7.5, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, len(nets) - 0.4)
        ax.set_ylim(0, 0.75)
        ax.grid(axis="y", lw=0.4, color="#dddddd")
        ax.set_axisbelow(True)

    marks(axes[2], NETS, (ppo, flo, both), 0.24)
    axes[2].set_ylabel("test success (12 m area)")
    axes[2].set_title("(c) Noise floor", fontsize=9)
    marks(axes[3], ["gru", "lstm"], (ppo, flo, rep, both), 0.2)
    axes[3].set_yticklabels([])
    axes[3].set_title("(d) PPO's rate", fontsize=9)
    hl = [plt.Line2D([], [], ls="", marker=mk, ms=5, mec="k", mfc=fc or "k", label=lab)
          for lab, _, _, mk, fc in (ppo, flo, rep, both)]
    fig.legend(handles=hl, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.76, -0.01), ncol=2,
               handletextpad=0.3, columnspacing=1.0)
    save(fig, out, "fig08_mechanism",
         "Mechanism. (a) Action-noise standard deviation (geometric mean of 5 seeds, 95% band) and (b) KL-adaptive "
         "learning rate (geometric mean, smoothed over 100 iterations) during training, dashed PPO, solid DC-λ. "
         "(c) Test success over the 40 conditions of the 12 m area for PPO, PPO with a lower bound of 0.5 on the "
         "action-noise std, and DC-λ. (d) The same for GRU and LSTM, with the floor also trained at PPO's learning "
         "rate (median PPO learning-rate trajectory replayed). Mean of 5 seeds with 95% Welch t interval; main protocol.")


def fig_consistency(out):
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for k_i, key in enumerate(["std", "long", "a15"]):
        title, cs = SETS[key]
        for i, m in enumerate(MEMS):
            y = i + (k_i - 1) * 0.24
            for src, mk in (("original", "s"), ("limiter", "o")):
                v, lo, hi = inter_ci(src, m, cs)
                dy = -0.05 if src == "original" else 0.05
                ax.plot([lo, hi], [y + dy, y + dy], color=SCOL[key], lw=1.2, alpha=0.5 if src == "original" else 0.9)
                ax.plot(v, y + dy, mk, ms=3.2, color=SCOL[key], mfc="white" if src == "original" else SCOL[key],
                        label=(title if (i == 0 and src == "limiter") else None))
    ax.plot([], [], "s", mfc="white", mec="k", ms=3.2, label="without altitude limit")
    ax.plot([], [], "o", color="k", ms=3.2, label="with altitude limit")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(MEMS)))
    ax.set_yticklabels([NAME[m] for m in MEMS])
    ax.invert_yaxis()
    ax.set_xlabel("interaction I (success rate)")
    legend_below(ax, ncol=2, dy=-0.2)
    save(fig, out, "figS1_test_protocol",
         "Supplementary. Interaction I measured with and without the test-time altitude limit (same policies, "
         "layouts and seeds). The estimates agree closely.")


def _light(name, lo, hi):
    """Colour map `name` cut to [lo, hi], so that its darkest ends are not used (light supplement heatmaps)."""
    from matplotlib.colors import ListedColormap
    return ListedColormap(plt.get_cmap(name)(np.linspace(lo, hi, 256)), name=f"{name}_light")


def fig_per_condition(out):
    cs = ALL
    M = np.zeros((len(cs), len(MEMS)))
    for j, m in enumerate(MEMS):
        for i, c in enumerate(cs):
            g = lambda cell: runs("limiter", cell, [c]).mean()  # noqa: E731
            M[i, j] = (g(f"{m}_dualclip_lamsched") - g(f"{m}_ppo")) - (g("mlp_dualclip_lamsched") - g("mlp_ppo"))
    fig, ax = plt.subplots(figsize=(3.3, 7.5))
    lim = np.abs(M).max()
    im = ax.imshow(M, cmap=_light("RdBu_r", 0.15, 0.85), vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(MEMS)))
    ax.set_xticklabels([NAME[m] for m in MEMS], rotation=45, ha="right")
    ax.set_yticks(range(len(cs)))
    ax.set_yticklabels(cs, fontsize=5.5)
    for y in (len(STD) - 0.5, len(STD) + len(LONG) - 0.5):
        ax.axhline(y, color="k", lw=0.8)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("interaction I")
    save(fig, out, "figS2_per_condition",
         "Supplementary. Interaction I per test condition (mean over 5 seeds). Lines separate the 14 standard "
         "missions, the 26 long missions (12 m) and the 6 conditions in the 15 m arena.")


# ------------------------------------------------------------------------------------------------- supplementary
CELLS = [f"{n}_{v}" for v in VERS for n in NETS]
CNAME = {f"{n}_{v}": f"{NAME[n]}, {'PPO' if v == 'ppo' else 'DC-λ'}" for n in NETS for v in VERS}


def fig_success_per_condition(out):
    M = np.array([[runs("limiter", c, [k]).mean() for c in CELLS] for k in ALL])
    fig, ax = plt.subplots(figsize=(5.0, 8.2))
    im = ax.imshow(M, cmap=_light("YlGnBu", 0.0, 0.7), vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CELLS)))
    ax.set_xticklabels([CNAME[c] for c in CELLS], rotation=60, ha="right", fontsize=6)
    ax.set_yticks(range(len(ALL)))
    ax.set_yticklabels(ALL, fontsize=5.5)
    ax.axvline(len(NETS) - 0.5, color="k", lw=1.0)
    for y in (len(STD) - 0.5, len(STD) + len(LONG) - 0.5):
        ax.axhline(y, color="k", lw=0.8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=3.6, color="k")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("test success rate (mean of 5 seeds)")
    save(fig, out, "figS3_success_per_condition",
         "Supplementary. Test success per condition for every network and PPO version (mean over 5 seeds, 512 "
         "layouts each). Left block: PPO; right block: dual-clip + lambda schedule ('both'). Horizontal lines separate "
         "standard missions, long missions (12 m) and the 15 m arena.")
    with open(os.path.join(out, "tables_success_per_condition.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition"] + [CNAME[c] for c in CELLS])
        for k, row in zip(ALL, M):
            w.writerow([k] + [f"{x:.4f}" for x in row])


METRICS = [("victims_found_frac", "victims confirmed (fraction)", 1),
           ("coverage_frac", "area covered (fraction)", 1),
           ("collision_rate", "collision rate", 1),
           ("out_of_bounds_rate", "out-of-bounds rate", 1),
           ("time_to_first_detection_s", "time to first detection (s)", 0),
           ("false_positives_per_episode", "false detections per episode", 0)]


def fig_metrics(out):
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.2))
    rows = []
    for ax, (m, lab, _) in zip(axes.flat, METRICS):
        for i, n in enumerate(NETS):
            for j, v in enumerate(VERS):
                r = runs("limiter", f"{n}_{v}", STD + LONG, m)
                lo, hi = mean_ci(r)
                x = i + (j - 0.5) * 0.36
                ax.bar(x, r.mean(), 0.34, color=COL[n] if j else "white", ec=COL[n], lw=1)
                ax.errorbar(x, r.mean(), yerr=[[r.mean() - lo], [hi - r.mean()]], color="k", lw=0.7, capsize=1.2)
                rows.append([m, NAME[n], VNAME[v], r.mean(), lo, hi])
        ax.set_xticks(range(len(NETS)))
        ax.set_xticklabels([NAME[n] for n in NETS], rotation=45, ha="right")
        ax.set_title(lab, fontsize=8)
    from matplotlib.patches import Patch
    fig.tight_layout()
    fig.legend(handles=[Patch(fc="white", ec="k", label="PPO"), Patch(fc="#444444", ec="k", label="dual-clip + GAE-λ schedule")],
               frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, out, "figS4_mission_metrics",
         "Supplementary. Mission metrics over the 40 conditions of the 12 m area (mean over 5 seeds of each run's mean over "
         "conditions; 95% Welch t interval over seeds). Hollow: PPO; filled: dual-clip + lambda schedule.")
    with open(os.path.join(out, "tables_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "network", "version", "mean", "lo", "hi"])
        w.writerows([r[:3] + [f"{x:.4f}" for x in r[3:]] for r in rows])


TIERS = {"easy": [c for c in TIER_CONDITIONS if c.startswith("t_easy")],
         "moderate": [c for c in TIER_CONDITIONS if c.startswith("t_mod")],
         "hard": [c for c in TIER_CONDITIONS if c.startswith("t_hard")],
         "combined": [c for c in TIER_CONDITIONS if c.startswith("t_comb")], "15 m area": A15}
TCOL = {"easy": "#009E73", "moderate": "#56B4E9", "hard": "#E69F00", "combined": "#CC79A7", "15 m area": "#D55E00"}


def fig_tiers(out):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    for t_i, (t, cs) in enumerate(TIERS.items()):
        for i, n in enumerate(NETS):
            for j, v in enumerate(VERS):
                r = runs("limiter", f"{n}_{v}", cs)
                x = t_i + (i - 2.5) * 0.14 + (j - 0.5) * 0.06
                ax.plot(x, r.mean(), "o", ms=3.2, mec=COL[n], mfc=COL[n] if j else "white", mew=0.9,
                        label=NAME[n] if (t_i == 0 and j == 1) else None)
    ax.set_xticks(range(len(TIERS)))
    ax.set_xticklabels([f"{t}\n({len(cs)})" for t, cs in TIERS.items()])
    ax.set_ylabel("test success (mean of 5 seeds)")
    ax.set_ylim(0, 1)
    legend_below(ax, ncol=6, dy=-0.2)
    ax.set_title("Success by difficulty tier (hollow PPO, filled DC-λ)")
    ax = axes[1]
    for t_i, (t, cs) in enumerate(TIERS.items()):
        for i, m in enumerate(MEMS):
            v, lo, hi = inter_ci("limiter", m, cs)
            y = i + (t_i - 2) * 0.15
            ax.plot([lo, hi], [y, y], color=TCOL[t], lw=1.3, alpha=0.8)
            ax.plot(v, y, "o", ms=3, color=TCOL[t], label=t if i == 0 else None)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(MEMS)))
    ax.set_yticklabels([NAME[m] for m in MEMS])
    ax.invert_yaxis()
    ax.set_xlabel("interaction I")
    legend_below(ax, ncol=3, dy=-0.2)
    ax.set_title("Interaction by tier")
    fig.tight_layout()
    save(fig, out, "figS5_tiers",
         "Supplementary. Left: success per difficulty tier of the 12 m test set (10 conditions each) and in the 15 m "
         "arena. Right: interaction I per tier with 95% Welch t intervals over seeds.")


FACTORS = [("victims", 0, {3: "3", 6: "6", 9: "9", 12: "12"}),
           ("pillars", 1, {4: "4", 6: "6", 8: "8"}),
           ("wind", 2, {"x1": "×1", "x2": "×2", "x3": "×3"}),
           ("detector", 3, {"clear": "no fog", "mild": "mild fog", "severe": "severe fog"}),
           ("position fixes", 4, {"1s": "0.5-1.5 s", "train": "1-3 s", "4s": "2-6 s", "never": "none"})]


def fig_factors(out):
    spec = {f"t_{_TIER_TAG[t]}{i:02d}": sp for t, specs in TIER_SPECS.items() for i, sp in enumerate(specs, 1)}
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 2.0), sharey=True)
    for ax, (fname, idx, levels) in zip(axes, FACTORS):
        xs = list(levels)
        for n in NETS:
            for v, ls in (("ppo", "--"), ("dualclip_lamsched", "-")):
                ys = []
                for lv in xs:
                    cs = [c for c, sp in spec.items() if sp[idx] == lv]
                    ys.append(runs("limiter", f"{n}_{v}", cs).mean() if cs else np.nan)
                ax.plot(range(len(xs)), ys, ls, marker="o", ms=2.5, color=COL[n], lw=1,
                        label=NAME[n] if (fname == "victims" and v != "ppo") else None)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([levels[x] for x in xs], rotation=40, ha="right", fontsize=6)
        ax.set_title(fname, fontsize=8)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("test success")
    for v, ls in (("ppo", "--"), ("dualclip_lamsched", "-")):
        axes[0].plot([], [], ls, color="k", lw=1, label=VNAME[v])
    legend_top(fig, axes[0], ncol=8)
    save(fig, out, "figS6_factors",
         "Supplementary. Mean test success (5 seeds) of the 12 m test conditions grouped by the level of each "
         "difficulty factor (the other factors vary across the conditions in each group). Dashed: PPO; solid: "
         "dual-clip + lambda schedule.")


def fig_learning_all(out, tb):
    fig, axes = plt.subplots(1, 6, figsize=(7.16, 1.9), sharey=True)
    vc = {"ppo": "#999999", "dualclip": "#56B4E9", "lamsched": "#E69F00", "dualclip_lamsched": "#000000"}
    for ax, n in zip(axes, NETS):
        for v in ALLV:
            r = tb.get(f"{n}_{v}", {}).get("Metrics/success_rate", [])
            if r:
                curve(ax, r, vc[v], "-", VNAME[v])
        ax.set_title(NAME[n])
        ax.set_xlabel("iteration")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("training success rate")
    legend_top(fig, axes[0], ncol=4)
    save(fig, out, "figS7_learning_all_versions",
         "Supplementary. Training success for all four PPO versions (PPO, dual-clip only, lambda schedule only, both), "
         "mean of 5 seeds with 95% CI.")


# ------------------------------------------------------------------------------------------------- tables
def tables(out, agg_rows, int_rows, tb):
    L = []
    L.append("% generated by scripts/uav_research/make_arena12_figures.py")
    L.append("\\begin{table}[t]\\centering\\caption{Test success (IQM [95\\% CI], rliable) per network and PPO "
             "version; 5 seeds, 512 layouts per condition.}\\label{tab:success}")
    L.append("\\begin{tabular}{lcccccc}\\toprule")
    L.append(" & \\multicolumn{2}{c}{Standard (14)} & \\multicolumn{2}{c}{Long, 12 m (26)} & "
             "\\multicolumn{2}{c}{15 m arena (6)}\\\\")
    L.append("Network & PPO & both & PPO & both & PPO & both\\\\\\midrule")
    idx = {(r[0], r[1], r[2]): r for r in agg_rows}
    for n in NETS:
        cells = []
        for key in ("std", "long", "a15"):
            for v in VERS:
                r = idx[(SETS[key][0], NAME[n], VNAME[v])]
                cells.append(f"{r[3]:.2f} [{r[4]:.2f}, {r[5]:.2f}]")
        L.append(f"{NAME[n]} & " + " & ".join(cells) + "\\\\")
    L.append("\\bottomrule\\end{tabular}\\end{table}\n")
    L.append("\\begin{table}[t]\\centering\\caption{Interaction $I$ between memory and the PPO modification (mean "
             "[95\\% Welch t interval over seeds]); $^*$: CI excludes 0.}\\label{tab:interaction}")
    L.append("\\begin{tabular}{lccc}\\toprule Network & Standard (14) & Long, 12 m (26) & 15 m arena (6)\\\\\\midrule")
    ir = {(r[0], r[1]): r for r in int_rows}
    for m in MEMS:
        cells = []
        for key in ("std", "long", "a15"):
            r = ir[(SETS[key][0], NAME[m])]
            star = "$^*$" if r[3] > 0 or r[4] < 0 else ""
            cells.append(f"{r[2]:+.2f} [{r[3]:+.2f}, {r[4]:+.2f}]{star}")
        L.append(f"{NAME[m]} & " + " & ".join(cells) + "\\\\")
    L.append("\\bottomrule\\end{tabular}\\end{table}\n")
    L.append("\\begin{table}[t]\\centering\\caption{Trainable parameters (actor + critic).}\\label{tab:params}")
    L.append("\\begin{tabular}{lr}\\toprule Network & Parameters\\\\\\midrule")
    with open(os.path.join(out, "tables_params.csv"), "w") as f:
        f.write("network,params_actor_critic,params_actor\n")
        for n in NETS:
            d = tb.get(f"{n}_ppo", {})
            pa = d.get("Model/num_params_actor_critic", [])
            pc = d.get("Model/num_params_actor", [])
            v = int(pa[0][-1]) if pa else -1
            va = int(pc[0][-1]) if pc else -1
            L.append(f"{NAME[n]} & {v:,}\\\\".replace(",", "{,}"))
            f.write(f"{NAME[n]},{v},{va}\n")
    L.append("\\bottomrule\\end{tabular}\\end{table}")
    open(os.path.join(out, "tables.tex"), "w").write("\n".join(L) + "\n")
    print("  tables.tex", flush=True)


def manifest(out):
    import platform
    import subprocess

    import matplotlib as mpl
    import rliable

    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    lines = ["# How these files were made", "",
             f"Command: `python scripts/uav_research/make_arena12_figures.py --out {os.path.relpath(out, ROOT)}`"
             " (from the IsaacLab root, conda env env_isaaclab). Deterministic: every bootstrap uses a fixed seed (0) "
             "and no dates are written into the PDF/PNG files, so re-running on the same data gives the same figures.",
             "", (f"- code: git {git('rev-parse', 'HEAD')} ({git('status', '--porcelain', 'scripts/uav_research') or 'clean'})"
                  if git('rev-parse', 'HEAD') else "- code: not a git checkout"),
             f"- python {platform.python_version()}, numpy {np.__version__}, matplotlib {mpl.__version__}, "
             f"rliable {getattr(rliable, '__version__', '1.2.0')}",
             f"- main results (altitude limit 4.9 m): {os.path.relpath(LIMIT, ROOT)}/testseed6/<condition>/<network>.csv",
             f"- grid test (component ablation, test-protocol comparison): {os.path.relpath(GRID, ROOT)}/testseed6/",
             f"- noise-floor controls: {os.path.relpath(GRID, ROOT)}/testseed6_controls/",
             f"- training curves: {os.path.relpath(LOGS, ROOT)}/sar_arena12_*/ (+ _resumed_parts for resumed runs); "
             "cached in _tb_cache.npz (delete it to re-read TensorBoard)", "",
             "Bootstrap settings: rliable stratified bootstrap, 2000 reps, 95% percentile intervals; interaction CIs "
             "are Welch t intervals over the 5 seeds of each cell (Welch-Satterthwaite degrees of freedom)."]
    open(os.path.join(out, "REPRODUCE.md"), "w").write("\n".join(lines) + "\n")


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("logs", "analysis",
                                                  "paper_figures_new"))
    out = os.path.join(ROOT, ap.parse_args().out)
    os.makedirs(out, exist_ok=True)
    np.random.seed(0)
    for n in NETS:
        for v in VERS:
            assert have("limiter", f"{n}_{v}", ALL), f"limiter test incomplete: {n}_{v}"
    print(f"writing {out}", flush=True)
    tb = load_tb(out)
    fig_environment(out)
    fig_learning(out, tb)
    agg = fig_rliable(out)
    fig_poi(out)
    fig_profiles(out)
    ints = fig_interaction(out)
    fig_ablation(out)
    fig_mechanism(out, tb)
    fig_consistency(out)
    fig_per_condition(out)
    fig_success_per_condition(out)
    fig_metrics(out)
    fig_tiers(out)
    fig_factors(out)
    fig_learning_all(out, tb)
    tables(out, agg, ints, tb)
    manifest(out)
    open(os.path.join(out, "CAPTIONS.md"), "w").write(
        "# Figure captions (12 m arena paper)\n\nGenerated by scripts/uav_research/make_arena12_figures.py. Main "
        "results use the test protocol with the flight-controller altitude limit (4.9 m) for every policy.\n\n"
        + "\n".join(CAPS))


if __name__ == "__main__":
    main()
