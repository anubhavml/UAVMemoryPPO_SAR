"""Limiter re-test vs the original grid test (test seed 6, 512 layouts per test, same 46 conditions).

Original:  logs/eval/test_without_limit/testseed6{,_baselines}/<cond>/*.csv
Limiter:   logs/eval/test_main/testseed6/<cond>/{<net>,baselines}.csv
           (altitude_limit 4.9 m, gain 2/s; policies and layouts unchanged)

Per run the score is the mean over a condition set; a cell (network x PPO version) is the mean over seeds 1-5;
95% CIs resample seeds within each cell (2000 reps), as in analyse_controls.py.
Interaction I = [S(mem, both) - S(mem, ppo)] - [S(mlp, both) - S(mlp, ppo)], both = dualclip_lamsched.
Condition sets: standard missions (14, training battery 50 s), long missions 12 m (26), 15 m arena (6), all 46.
Networks/sets are reported only when complete in the limiter test (works during the run, phase by phase).

    python scripts/uav_research/analyse_limiter_retest.py      -> also writes <limiter dir>/limiter_results.txt
"""

import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from evaluate_conditions import ARENA15_CONDITIONS, TIER_CONDITIONS  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
G = os.path.join(ROOT, "logs/eval/test_without_limit")
L = os.path.join(ROOT, "logs/eval/test_main")
NETS = ["mlp", "gru", "lstm", "gtrxl", "xlstm", "mamba"]
VERS = ["ppo", "dualclip_lamsched"]
BASE = ["lawnmower", "belief", "lawnmower_priv"]
REPS = 2000
STD = [c for c, v in TIER_CONDITIONS.items() if v.get("battery_endurance_s", 50.0) == 50.0]
LONG = [c for c, v in TIER_CONDITIONS.items() if v.get("battery_endurance_s", 50.0) != 50.0]
A15 = list(ARENA15_CONDITIONS)
SETS = {"standard missions (14)": STD, "long missions 12 m (26)": LONG, "15 m arena (6)": A15,
        "all 46": STD + LONG + A15}

D = {"original": {}, "limiter": {}}  # src -> (net, ver, cond, seed) -> row
B = {"original": {}, "limiter": {}}  # src -> (baseline, cond) -> row
for f in glob.glob(f"{G}/testseed6/*/*.csv"):
    for r in csv.DictReader(open(f)):
        if r["l1"] in VERS:
            D["original"][(r["l2"], r["l1"], r["condition"], int(r["seed"]))] = r
for f in glob.glob(f"{G}/testseed6_baselines/*/baselines.csv"):
    for r in csv.DictReader(open(f)):
        B["original"][(r["l1"], r["condition"])] = r
for f in glob.glob(f"{L}/testseed6/*/*.csv"):
    for r in csv.DictReader(open(f)):
        if os.path.basename(f) == "baselines.csv":
            B["limiter"][(r["l1"], r["condition"])] = r
        else:
            D["limiter"][(r["l2"], r["l1"], r["condition"], int(r["seed"]))] = r

out = []


def say(s=""):
    print(s)
    out.append(s)


def complete(net, cs):
    return all((net, v, c, s) in D["limiter"] for v in VERS for c in cs for s in range(1, 6))


def runs(src, net, ver, cs, m="success_rate"):
    return np.array([np.mean([float(D[src][(net, ver, c, s)][m]) for c in cs]) for s in range(1, 6)])


def ci(cells, stat, rng):
    xs = [stat(*[c[rng.integers(0, len(c), len(c))] for c in cells]) for _ in range(REPS)]
    return np.percentile(xs, 2.5), np.percentile(xs, 97.5)


def fmt(v, lo, hi):
    return f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]{'*' if lo > 0 or hi < 0 else ' '}"


inter = lambda mb, mp, lb, lp: (mb.mean() - mp.mean()) - (lb.mean() - lp.mean())  # noqa: E731

say("Limiter re-test vs original (test seed 6, 512 layouts; seeds 1-5; * = 95% CI excludes 0)")
say("complete in limiter test: " + ", ".join(
    f"{n}[{'+'.join(k.split(' (')[0].split()[0] for k, cs in SETS.items() if k != 'all 46' and complete(n, cs))}]"
    for n in NETS))

for name, cs in SETS.items():
    if not complete("mlp", cs):
        continue
    nets = [n for n in NETS if complete(n, cs)]
    say(f"\n=== {name} ===")
    say(f"{'net':6s} {'ppo orig':>9s} {'ppo lim':>8s} {'both orig':>10s} {'both lim':>9s} {'OOB lim ppo/both':>17s}")
    for n in nets:
        o = [runs("original", n, v, cs).mean() for v in VERS]
        li = [runs("limiter", n, v, cs).mean() for v in VERS]
        oob = [runs("limiter", n, v, cs, "out_of_bounds_rate").mean() for v in VERS]
        say(f"{n:6s} {o[0]:9.3f} {li[0]:8.3f} {o[1]:10.3f} {li[1]:9.3f} {oob[0]:8.3f}/{oob[1]:.3f}")
    say("interaction I (vs MLP):           original                     limiter")
    for n in nets:
        if n == "mlp":
            continue
        parts = []
        for src in ["original", "limiter"]:
            rng = np.random.default_rng(0)
            cells = [runs(src, n, VERS[1], cs), runs(src, n, VERS[0], cs),
                     runs(src, "mlp", VERS[1], cs), runs(src, "mlp", VERS[0], cs)]
            parts.append(fmt(inter(*cells), *ci(cells, inter, rng)))
        say(f"  {n:6s} {parts[0]:>32s}   {parts[1]:>32s}")

# baselines vs best RL cell, per set
if B["limiter"]:
    say("\n=== Classical baselines vs RL (mean success; RL = best cell mean over seeds) ===")
    for name, cs in SETS.items():
        if not all((b, c) in B["limiter"] for b in BASE for c in cs):
            continue
        row = [f"{b} {np.mean([float(B['original'][(b, c)]['success_rate']) for c in cs]):.3f}->"
               f"{np.mean([float(B['limiter'][(b, c)]['success_rate']) for c in cs]):.3f}" for b in BASE]
        nets = [n for n in NETS if complete(n, cs)]
        best = max(((runs("limiter", n, v, cs).mean(), f"{n} {v}") for n in nets for v in VERS), default=(np.nan, "-"))
        say(f"{name:26s} " + "  ".join(row) + f"   best RL (limiter) {best[1]} {best[0]:.3f}")

open(os.path.join(L, "limiter_results.txt"), "w").write("\n".join(out) + "\n")
