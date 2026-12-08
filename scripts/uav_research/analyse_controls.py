"""Mechanism controls and tuned classical baselines vs the main grid (test seed 6, 512 layouts per test).

Controls (scheduler.CONTROLS): noise floor 0.5 under plain PPO (gru, lstm, mlp) and noise cap 1.0 on the MLP under
"both" (dualclip_lamsched). Questions:
  floor  does plain PPO + floor reach "both" for GRU/LSTM? share of the "both" gain recovered = (floor - ppo) /
         (both - ppo); interaction of the floor itself, I = [S(mem, floor) - S(mem, ppo)] - [S(mlp, floor) - S(mlp, ppo)]
  cap    is the MLP's small gain from "both" caused by its noise running away? S(mlp, both_cap1) vs S(mlp, both), and
         the "both" interaction with the capped MLP as reference
Per run the score is the mean over a condition set; a cell is the mean over seeds 1-5; 95% CIs resample seeds within
each cell (2000 reps). Noise std trajectories: Policy/mean_noise_std from the training logs (resumed runs joined).
Baselines: deterministic, one row per condition; compared with the mean and the best seed of each RL cell.

    python scripts/uav_research/analyse_controls.py [--out logs/analysis/controls_baselines_analysis]
"""

import argparse
import csv
import datetime as dt
import glob
import io
import os
from contextlib import redirect_stdout

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
E = os.path.join(ROOT, "logs", "eval", "test_without_limit")
RUNS = os.path.join(ROOT, "logs", "rsl_rl")
NETS = ["mlp", "gru", "lstm", "gtrxl", "xlstm", "mamba"]
L1 = ["ppo", "dualclip", "lamsched", "dualclip_lamsched"]
CTRL = ["ppo_floor05", "dualclip_lamsched_cap1"]
BASE = ["lawnmower", "belief", "lawnmower_priv"]
TIERS = ["easy", "mod", "hard", "comb"]
METRICS = ["success_rate", "victims_found_frac"]
REPS = 2000

# --- load tests ---
d = {}  # (net, l1, condition, seed) -> row
for f in glob.glob(f"{E}/testseed6/*/*.csv") + glob.glob(f"{E}/testseed6_controls/*/*.csv"):
    for r in csv.DictReader(open(f)):
        d[(r["l2"], r["l1"], r["condition"], int(r["seed"]))] = r
b = {}  # (baseline, condition) -> row
for f in glob.glob(f"{E}/testseed6_baselines/*/*.csv"):
    for r in csv.DictReader(open(f)):
        b[(r["l1"], r["condition"])] = r
conds = sorted({k[2] for k in d})
T40 = [c for c in conds if c.startswith("t_")]
A15 = [c for c in conds if c.startswith("a15_")]
SETS = {"12 m, all 40": T40, **{f"12 m, {t} (10)": [c for c in T40 if c.startswith(f"t_{t}")] for t in TIERS},
        "15 m, all 6": A15, "training condition t_easy01": ["t_easy01"]}


def runs(net, l1, cs, m):
    """Per-seed scores (mean over conditions cs) of one cell, as an array over seeds 1-5."""
    return np.array([np.mean([float(d[(net, l1, c, s)][m]) for c in cs]) for s in range(1, 6)])


def ci(cells, stat, rng):
    xs = [stat(*[c[rng.integers(0, len(c), len(c))] for c in cells]) for _ in range(REPS)]
    return np.percentile(xs, 2.5), np.percentile(xs, 97.5)


def fmt(v, lo, hi, sign=True):
    f = "+.3f" if sign else ".3f"
    star = "*" if lo > 0 or hi < 0 else " "
    return f"{v:{f}} [{lo:{f}}, {hi:{f}}]{star}"


def noise_std(net, l1):
    """Policy/mean_noise_std per seed as {seed: (steps, values)}; the parts of a resumed run (_resumed_parts) are joined
    by iteration, the later part winning where they overlap."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    out = {}
    for s in range(1, 6):
        series = {}
        parts = glob.glob(f"{RUNS}/_resumed_parts/sar_arena12_{net}_{l1}/*{net}_{l1}_s{s}*")
        for run in sorted(parts, key=os.path.basename) + glob.glob(f"{RUNS}/sar_arena12_{net}_{l1}/*{net}_{l1}_s{s}"):
            ea = EventAccumulator(run, size_guidance={"scalars": 0})
            ea.Reload()
            if "Policy/mean_noise_std" in ea.Tags()["scalars"]:
                series.update({e.step: e.value for e in ea.Scalars("Policy/mean_noise_std")})
        if series:
            st = np.array(sorted(series))
            out[s] = (st, np.array([series[k] for k in st]))
    return out


def report(rng):
    print(f"Mechanism controls and tuned baselines, test seed 6, 512 layouts per test ({dt.date.today()})")
    print("cell = mean over seeds 1-5 of each run's mean over the condition set; [95% CI, seeds resampled]; "
          "* = CI excludes 0\n")

    for m in METRICS:
        print(f"\n######## {m}")
        for name, cs in SETS.items():
            S = {(n, v): runs(n, v, cs, m) for n in NETS for v in L1}
            S.update({(n, v): runs(n, v, cs, m) for n in ("gru", "lstm", "mlp") for v in ["ppo_floor05"]})
            S[("mlp", "dualclip_lamsched_cap1")] = runs("mlp", "dualclip_lamsched_cap1", cs, m)
            print(f"\n=== {name}")
            print("  cell means:  ppo / ppo+floor0.5 / both / both+cap1.0")
            for n in ("mlp", "gru", "lstm"):
                cap = f"{S[(n, 'dualclip_lamsched_cap1')].mean():.3f}" if n == "mlp" else "  -  "
                print(f"    {n:5s} {S[(n, 'ppo')].mean():.3f} / {S[(n, 'ppo_floor05')].mean():.3f} / "
                      f"{S[(n, 'dualclip_lamsched')].mean():.3f} / {cap}")
            print("  floor:")
            for n in ("gru", "lstm"):
                p, f, bo, mp, mf = (S[(n, "ppo")], S[(n, "ppo_floor05")], S[(n, "dualclip_lamsched")],
                                    S[("mlp", "ppo")], S[("mlp", "ppo_floor05")])
                gain = lambda a, c: c.mean() - a.mean()  # noqa: E731
                share = gain(p, f) / gain(p, bo) if abs(gain(p, bo)) > 0.02 else float("nan")
                I_f = lambda a, c, x, y: (c.mean() - a.mean()) - (y.mean() - x.mean())  # noqa: E731
                print(f"    {n:5s} floor gain {fmt(gain(p, f), *ci([p, f], gain, rng))}   both gain "
                      f"{fmt(gain(p, bo), *ci([p, bo], gain, rng))}   share recovered {share:.2f}")
                print(f"          floor vs both {fmt(f.mean() - bo.mean(), *ci([bo, f], gain, rng))}   "
                      f"interaction of floor {fmt(I_f(p, f, mp, mf), *ci([p, f, mp, mf], I_f, rng))}")
            mp, mb, mc = S[("mlp", "ppo")], S[("mlp", "dualclip_lamsched")], S[("mlp", "dualclip_lamsched_cap1")]
            gain = lambda a, c: c.mean() - a.mean()  # noqa: E731
            print(f"  cap (MLP): both+cap - both {fmt(gain(mb, mc), *ci([mb, mc], gain, rng))}   "
                  f"both gain {fmt(gain(mp, mb), *ci([mp, mb], gain, rng))} -> with cap "
                  f"{fmt(gain(mp, mc), *ci([mp, mc], gain, rng))}")
            I_b = lambda a, c, x, y: (c.mean() - a.mean()) - (y.mean() - x.mean())  # noqa: E731
            for n in ("gru", "lstm"):
                p, bo = S[(n, "ppo")], S[(n, "dualclip_lamsched")]
                print(f"    {n:5s} 'both' interaction vs MLP {fmt(I_b(p, bo, mp, mb), *ci([p, bo, mp, mb], I_b, rng))}"
                      f"   vs capped MLP {fmt(I_b(p, bo, mp, mc), *ci([p, bo, mp, mc], I_b, rng))}")

    print("\n\n######## noise std (Policy/mean_noise_std), mean over seeds [min-max over seeds], at iteration")
    its = [0, 100, 250, 500, 1000, 1499]
    print("  cell                          " + "  ".join(f"{i:>17d}" for i in its))
    cells = [(n, v) for n in ("mlp", "gru", "lstm") for v in ("ppo", "ppo_floor05", "dualclip_lamsched")]
    cells += [("mlp", "dualclip_lamsched_cap1")] + [(n, v) for n in ("gtrxl", "xlstm", "mamba")
                                                   for v in ("ppo", "dualclip_lamsched")]
    for n, v in cells:
        ser = noise_std(n, v)
        row = []
        for i in its:
            vals = [y[np.searchsorted(st, i)] for st, y in ser.values()
                    if np.searchsorted(st, i) < len(st) and abs(st[np.searchsorted(st, i)] - i) <= 10]
            row.append(f"{np.mean(vals):.2f} [{min(vals):.2f}-{max(vals):.2f}]" if vals else "-")
        cover = sum(len(st) >= 1400 for st, _ in ser.values())
        print(f"  {n + '_' + v:30s}" + "  ".join(f"{x:>17s}" for x in row) + f"   ({cover}/5 seeds complete)")

    print("\n\n######## tuned classical baselines vs RL (success_rate; RL = mean over seeds / best seed)")
    cellsRL = [(n, "dualclip_lamsched") for n in NETS] + [("gru", "ppo"), ("lstm", "ppo")]
    for name, cs in SETS.items():
        bl = {k: np.mean([float(b[(k, c)]["success_rate"]) for c in cs]) for k in BASE}
        rl = {c: runs(*c, cs, "success_rate") for c in cellsRL}
        best = max(rl, key=lambda c: rl[c].mean())
        print(f"  {name:28s} lawnmower {bl['lawnmower']:.3f}  belief {bl['belief']:.3f}  priv {bl['lawnmower_priv']:.3f}"
              f"   best RL {best[0]}_{best[1]} {rl[best].mean():.3f} (best seed {rl[best].max():.3f})"
              f"   MLP both {rl[('mlp', 'dualclip_lamsched')].mean():.3f}")
    print("\n  per condition: conditions where the best RL cell (mean) beats the best baseline")
    wins = []
    for c in T40 + A15:
        bb = max(BASE, key=lambda k: float(b[(k, c)]["success_rate"]))
        rr = max(cellsRL, key=lambda x: runs(*x, [c], "success_rate").mean())
        sb, sr = float(b[(bb, c)]["success_rate"]), runs(*rr, [c], "success_rate").mean()
        wins.append((c, bb, sb, rr, sr))
        if sr > sb:
            print(f"    {c:12s} {rr[0]}_{rr[1]} {sr:.3f} > {bb} {sb:.3f}")
    print(f"  RL ahead on {sum(sr > sb for *_, sb, _, sr in wins)} of {len(wins)} conditions "
          f"(best baseline per condition vs best RL cell mean)")
    print("\n  baseline failure modes, mean over 12 m / 15 m conditions: collision / out-of-bounds / battery")
    for k in BASE:
        for name, cs in (("12 m", T40), ("15 m", A15)):
            fm = [np.mean([float(b[(k, c)][x]) for c in cs]) for x in
                  ("collision_rate", "out_of_bounds_rate", "battery_depleted_rate")]
            print(f"    {k:15s} {name}  {fm[0]:.3f} / {fm[1]:.3f} / {fm[2]:.3f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=os.path.join(ROOT, "logs", "analysis",
                                                 f"SAR_controls_baselines_analysis_{dt.date.today()}"))
    a = p.parse_args()
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(np.random.default_rng(0))
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "controls_baselines.txt"), "w").write(buf.getvalue())
    print(buf.getvalue())


if __name__ == "__main__":
    main()
