"""Additional analyses (sensing factors, failure modes, log-odds scale, components), from the logged test results only.

    python scripts/uav_research/controls_numbers_1.py --out <paper dir>/NUMBERS_controls_1.md

No new training or evaluation. Same data and helpers as make_arena12_figures.py / paper_numbers_arena12.py
(main protocol = altitude limit; run score = mean over the condition set; 5 seeds per cell; Welch 95% intervals).
Sections:
  B1 interaction by position-fix level and wind level (12 m, 40 conditions)
  B2 collision and out-of-area rates per network and PPO version, with gains and interaction
  B3 interaction on the logit scale (run-level logit of the success rate; per-condition logit as a check)
  B4 KL-adaptive learning rate of the noise-floor cells next to PPO and DC-lambda
  B5 component interactions and second-order (synergy) contrasts
  B6 heterogeneity of the DC-lambda gain across the five memory networks; seed-bootstrap rank distributions
  B7 interaction on the fraction of victims confirmed
  B8 test-protocol comparison of out-of-area rates (altitude limit vs none) as a proxy for ceiling exits prevented
"""

from __future__ import annotations

import argparse
import itertools
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import make_arena12_figures as F  # noqa: E402
from evaluate_conditions import TIER_SPECS, _TIER_TAG  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--tb", default=os.path.join(F.ROOT, "logs/analysis/paper_figures"))
args = ap.parse_args()
L = []
say = L.append
C12 = F.STD + F.LONG
SPEC = {f"t_{_TIER_TAG[t]}{i:02d}": s for t, specs in TIER_SPECS.items() for i, s in enumerate(specs, 1)}
BOTH, PPO = "dualclip_lamsched", "ppo"
CTRL = {"MLP": ("mlp_ppo", "mlp_dualclip_lamsched"),
        "C (MLP + true position)": ("mlp_ppo_privpos", "mlp_dualclip_lamsched_privpos")}


def fmt(v, lo, hi, d=3):
    return f"{v:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]{'*' if lo > 0 or hi < 0 else ''}"


def logit(p):
    return np.log(p / (1 - p))


def R(cell, cs, m="success_rate", tf=None, src="limiter"):
    x = F.runs(src, cell, cs, m)
    return tf(x) if tf else x


def cond_logit(cell, cs, src="limiter"):
    """run score = mean over conditions of the per-condition logit, with (k + 0.5) / (n + 1), n = 512"""
    k = F.mat(src, cell, cs) * 512
    return logit((k + 0.5) / 513).mean(1)


def per_I(mem, cs, m="success_rate", tf=None, ctrl=CTRL["MLP"], score=None):
    S = score or (lambda c: R(c, cs, m, tf))
    return F.welch([S(f"{mem}_{BOTH}"), S(f"{mem}_{PPO}"), S(ctrl[1]), S(ctrl[0])], [1, -1, -1, 1])


def mean_I(cs, m="success_rate", tf=None, ctrl=CTRL["MLP"], score=None):
    S = score or (lambda c: R(c, cs, m, tf))
    g, w = [], []
    for mem in F.MEMS:
        g += [S(f"{mem}_{BOTH}"), S(f"{mem}_{PPO}")]
        w += [0.2, -0.2]
    return F.welch(g + [S(ctrl[1]), S(ctrl[0])], w + [-1, 1])


def holm(ps):
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


say("# Additional analyses (control set 1) (scripts/uav_research/controls_numbers_1.py)\n")
say("Main protocol (altitude limit 4.9 m), test seed 6, 512 episodes per condition and policy. A run's score is its "
    "mean over the condition set; cells have 5 seeds; intervals are 95% Welch t over seeds; `*` = interval excludes 0. "
    "Mean I = mean interaction over the five memory networks against the MLP.\n")

# ---------------------------------------------------------------------------------------------------- B1
say("## B1 Interaction by position-fix level and by wind level (12 m area)\n")
say("Factor levels are not orthogonal to the other factors (victims, pillars, fog), so each row averages over "
    "different mixes of the remaining factors.\n")
FACT = {"position fix": (4, [("1s", "gaps 0.5-1.5 s"), ("train", "training gaps 1-3 s (+blackouts)"),
                             ("4s", "gaps 2-6 s"), ("never", "no fixes (odometry)")]),
        "wind": (2, [("x1", "training wind"), ("x2", "2x wind"), ("x3", "3x wind")])}
for fname, (idx, levels) in FACT.items():
    say(f"\n### {fname}\n")
    say("| level | n cond. | MLP PPO -> DC-λ | memory mean PPO -> DC-λ | mean I | GRU | LSTM | GTrXL | xLSTM | Mamba |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for lev, lab in levels:
        cs = [c for c in C12 if SPEC[c][idx] == lev]
        mlp = (R("mlp_ppo", cs).mean(), R(f"mlp_{BOTH}", cs).mean())
        mem = (np.mean([R(f"{m}_ppo", cs).mean() for m in F.MEMS]), np.mean([R(f"{m}_{BOTH}", cs).mean() for m in F.MEMS]))
        e, lo, hi, _ = mean_I(cs)
        per = [fmt(*per_I(m, cs)[:3], d=2) for m in F.MEMS]
        say(f"| {lab} | {len(cs)} | {mlp[0]:.3f} -> {mlp[1]:.3f} | {mem[0]:.3f} -> {mem[1]:.3f} | "
            f"{fmt(e, lo, hi)} | " + " | ".join(per) + " |")

# ---------------------------------------------------------------------------------------------------- B2
say("\n## B2 Collision and out-of-area rates (12 m area, 40 conditions)\n")
for met, lab in (("collision_rate", "collision"), ("out_of_bounds_rate", "out of area (incl. ceiling)"),
                 ("success_rate", "success")):
    say(f"\n### {lab}\n")
    say("| network | PPO mean ± sd | DC-λ mean ± sd | DC-λ − PPO [95% CI] |")
    say("|---|---|---|---|")
    for n in F.NETS:
        a, b = R(f"{n}_ppo", C12, met), R(f"{n}_{BOTH}", C12, met)
        say(f"| {F.NAME[n]} | {a.mean():.3f} ± {a.std(ddof=1):.3f} | {b.mean():.3f} ± {b.std(ddof=1):.3f} | "
            f"{fmt(*F.welch([b, a], [1, -1])[:3])} |")
    say(f"\nmean I on {lab}: {fmt(*mean_I(C12, met)[:3])}; per network: " +
        "; ".join(f"{F.NAME[m]} {fmt(*per_I(m, C12, met)[:3])}" for m in F.MEMS))

# ---------------------------------------------------------------------------------------------------- B3
say("\n## B3 Interaction on the logit scale\n")
say("Run-level: logit of each run's success rate over the condition set. Per-condition: mean over conditions of "
    "logit((k + 0.5) / 513). The interaction is a difference of log-odds gains; exp(gain) is the odds ratio.\n")
for key in ("12m", "std", "long", "a15"):
    name, cs = F.SETS.get(key, ("12 m area, all (40)", C12)) if key != "12m" else ("12 m area, all (40)", C12)
    say(f"\n### {name}\n")
    for ctrl_lab, ctrl in CTRL.items():
        e, lo, hi, p = mean_I(cs, tf=logit, ctrl=ctrl)
        e2, lo2, hi2, p2 = mean_I(cs, ctrl=ctrl, score=lambda c, cs=cs: cond_logit(c, cs))
        pr = [per_I(m, cs, tf=logit, ctrl=ctrl) for m in F.MEMS]
        adj = holm([x[3] for x in pr])
        say(f"- vs {ctrl_lab}: mean I (run-level logit) {fmt(e, lo, hi)}, p = {p:.2g}; "
            f"(per-condition logit) {fmt(e2, lo2, hi2)}, p = {p2:.2g}")
        say("  - per network (run-level logit, p, Holm p): " + "; ".join(
            f"{F.NAME[m]} {fmt(*x[:3], d=2)} p={x[3]:.2g} ({a:.2g})" for m, x, a in zip(F.MEMS, pr, adj)))
    say("- log-odds gain DC-λ − PPO (run-level), odds ratio: " + "; ".join(
        f"{F.NAME[n]} {fmt(*F.welch([R(f'{n}_{BOTH}', cs, tf=logit), R(f'{n}_ppo', cs, tf=logit)], [1, -1])[:3], d=2)} "
        f"(OR {np.exp(R(f'{n}_{BOTH}', cs, tf=logit).mean() - R(f'{n}_ppo', cs, tf=logit).mean()):.2f})"
        for n in F.NETS))
    say("- log-odds gain, control C: " + fmt(*F.welch([R(CTRL['C (MLP + true position)'][1], cs, tf=logit),
                                                         R(CTRL['C (MLP + true position)'][0], cs, tf=logit)], [1, -1])[:3], d=2))

# ---------------------------------------------------------------------------------------------------- B4
say("\n## B4 KL-adaptive learning rate of the noise-floor cells (median over seeds of the mean over iterations "
    "1-300 / last 300)\n")
tb = F.load_tb(args.tb)
for n in ("mlp", "gru", "lstm"):
    row = []
    for cell, lab in ((f"{n}_ppo", "PPO"), (f"{n}_ppo_floor05", "PPO + floor 0.5"), (f"{n}_{BOTH}", "DC-λ")):
        rs = tb[cell]["Loss/learning_rate"]
        row.append(f"{lab} {np.median([r[:300].mean() for r in rs]):.1e} / {np.median([r[-300:].mean() for r in rs]):.1e}")
    say(f"- {F.NAME[n]}: " + "; ".join(row))
say("\nRatio floor / PPO and DC-λ / PPO of the late learning rate (median over seeds, last 300 iterations):")
for n in ("mlp", "gru", "lstm"):
    med = {c: np.median([r[-300:].mean() for r in tb[c]["Loss/learning_rate"]])
           for c in (f"{n}_ppo", f"{n}_ppo_floor05", f"{n}_{BOTH}")}
    say(f"- {F.NAME[n]}: floor/PPO {med[f'{n}_ppo_floor05'] / med[f'{n}_ppo']:.2f}, "
        f"DC-λ/PPO {med[f'{n}_{BOTH}'] / med[f'{n}_ppo']:.2f}")
say("\nFinal noise std (mean of last 50 iterations; median over seeds):")
for n in ("mlp", "gru", "lstm"):
    say(f"- {F.NAME[n]}: " + ", ".join(
        f"{lab} {np.median([r[-50:].mean() for r in tb[c]['Policy/mean_noise_std']]):.2f}"
        for c, lab in ((f"{n}_ppo", "PPO"), (f"{n}_ppo_floor05", "floor"), (f"{n}_{BOTH}", "DC-λ"))))

# ---------------------------------------------------------------------------------------------------- B5
say("\n## B5 Components and synergy (12 m area, 40 conditions)\n")
say("| network | I dual-clip | I GAE-λ schedule | I both | synergy I(both) − I(dc) − I(λ) |")
say("|---|---|---|---|---|")
for m in F.MEMS:
    comp = [F.inter_ci("limiter", m, C12, vers=(PPO, v)) for v in ("dualclip", "lamsched", BOTH)]
    g, w = [], []
    for n, sgn in ((m, 1), ("mlp", -1)):
        for v, c in ((BOTH, 1), ("dualclip", -1), ("lamsched", -1), (PPO, 1)):
            g.append(R(f"{n}_{v}", C12)); w.append(sgn * c)
    say(f"| {F.NAME[m]} | " + " | ".join(fmt(*x, d=2) for x in comp) + f" | {fmt(*F.welch(g, w)[:3], d=2)} |")
say("\nMLP gains, version − PPO: " + "; ".join(
    f"{F.VNAME[v]} {fmt(*F.welch([R(f'mlp_{v}', C12), R('mlp_ppo', C12)], [1, -1])[:3])}"
    for v in ("dualclip", "lamsched", BOTH)))
g, w = [], []
for v, lab in (("dualclip", "dual-clip"), ("lamsched", "GAE-λ schedule")):
    gg, ww = [], []
    for m in F.MEMS:
        gg += [R(f"{m}_{v}", C12), R(f"{m}_ppo", C12)]; ww += [0.2, -0.2]
    say(f"- mean I {lab} alone: {fmt(*F.welch(gg + [R(f'mlp_{v}', C12), R('mlp_ppo', C12)], ww + [-1, 1])[:3])}")

# pooled second-order (synergy) contrast, DC-λ minus dual-clip-alone interaction, and minimum detectable effects


def _mean_I_terms(v1, v0, k=1.0):
    """weights per cell of k * (mean over the memory networks of I(v1 vs v0))"""
    wt = {}
    for m in F.MEMS:
        wt[f"{m}_{v1}"] = wt.get(f"{m}_{v1}", 0.0) + 0.2 * k
        wt[f"{m}_{v0}"] = wt.get(f"{m}_{v0}", 0.0) - 0.2 * k
    wt[f"mlp_{v1}"] = wt.get(f"mlp_{v1}", 0.0) - k
    wt[f"mlp_{v0}"] = wt.get(f"mlp_{v0}", 0.0) + k
    return wt


def _welch_cells(*terms):
    """Welch interval of a sum of contrasts. Each cell enters once with its net weight: the cells are the
    independent groups, so a cell shared by several contrasts (e.g. the PPO cells) must not be counted twice."""
    wt = {}
    for t in terms:
        for c, x in t.items():
            wt[c] = wt.get(c, 0.0) + x
    cells = [c for c, x in wt.items() if abs(x) > 1e-12]
    return F.welch([R(c, C12) for c in cells], [wt[c] for c in cells])


syn = [_mean_I_terms(v, PPO, k) for v, k in ((BOTH, 1), ("dualclip", -1), ("lamsched", -1))]
say(f"- pooled synergy, mean over the memory networks of I(both) − I(dc) − I(λ): {fmt(*_welch_cells(*syn)[:3])}")
say(f"- mean I(both) − mean I(dual-clip alone): "
    f"{fmt(*_welch_cells(_mean_I_terms(BOTH, PPO), _mean_I_terms('dualclip', PPO, -1))[:3])}")


def _mde(groups, weights, power=0.8):
    terms = [w * w * g.var(ddof=1) / len(g) for g, w in zip(groups, weights)]
    se = np.sqrt(sum(terms))
    df = sum(terms) ** 2 / sum(t * t / (len(g) - 1) for t, g in zip(terms, groups) if t > 0)
    return (stats.t.ppf(0.975, df) + stats.t.ppf(power, df)) * se


_wm = _mean_I_terms(BOTH, PPO)
mde_mean = _mde([R(c, C12) for c in _wm], list(_wm.values()))
mde_net = [_mde([R(f"{m}_{BOTH}", C12), R(f"{m}_ppo", C12), R(f"mlp_{BOTH}", C12), R("mlp_ppo", C12)], [1, -1, -1, 1])
           for m in F.MEMS]
say(f"- smallest interaction detectable with 80% power (two-sided 0.05, observed seed variances): mean I "
    f"{mde_mean:.3f}; per network " + ", ".join(f"{F.NAME[m]} {d:.3f}" for m, d in zip(F.MEMS, mde_net)))

# ---------------------------------------------------------------------------------------------------- B6
say("\n## B6 Heterogeneity of the DC-λ gain across the five memory networks (12 m area, 40 conditions)\n")
gains, var = [], []
for m in F.MEMS:
    b, a = R(f"{m}_{BOTH}", C12), R(f"{m}_ppo", C12)
    gains.append(b.mean() - a.mean()); var.append(b.var(ddof=1) / 5 + a.var(ddof=1) / 5)
gains, var = np.array(gains), np.array(var)
wts = 1 / var
pooled = (wts * gains).sum() / wts.sum()
Q = (wts * (gains - pooled) ** 2).sum()
pQ = stats.chi2.sf(Q, len(gains) - 1)
I2 = max(0.0, (Q - (len(gains) - 1)) / Q) if Q > 0 else 0.0
say(f"- gains: " + ", ".join(f"{F.NAME[m]} {g:+.3f} (se {np.sqrt(v):.3f})" for m, g, v in zip(F.MEMS, gains, var)))
say(f"- Cochran Q = {Q:.2f}, df = 4, p = {pQ:.2g}, I² = {100 * I2:.0f}% (inverse-variance pooled gain {pooled:+.3f})")
gl, gm = np.argmax(gains), np.argmin(gains)
say(f"- largest minus smallest gain ({F.NAME[F.MEMS[gl]]} − {F.NAME[F.MEMS[gm]]}): " + fmt(*F.welch(
    [R(f"{F.MEMS[gl]}_{BOTH}", C12), R(f"{F.MEMS[gl]}_ppo", C12), R(f"{F.MEMS[gm]}_{BOTH}", C12),
     R(f"{F.MEMS[gm]}_ppo", C12)], [1, -1, -1, 1])[:3]))
rng = np.random.default_rng(20261129)
B = 10000
ranks = {v: np.zeros((5, 5)) for v in (PPO, BOTH)}
tau = []
for _ in range(B):
    mv = {}
    for v in (PPO, BOTH):
        means = np.array([R(f"{m}_{v}", C12)[rng.integers(0, 5, 5)].mean() for m in F.MEMS])
        r = (-means).argsort().argsort()  # 0 = best
        ranks[v][np.arange(5), r] += 1
        mv[v] = r
    tau.append(stats.kendalltau(mv[PPO], mv[BOTH])[0])
say(f"\nSeed-bootstrap rank distributions ({B} resamples of the 5 seeds within each cell; rank 1 = highest success):")
for v in (PPO, BOTH):
    say(f"\n{F.VNAME[v]}:\n")
    say("| network | point rank | P(rank 1) | P(2) | P(3) | P(4) | P(5) |")
    say("|---|---|---|---|---|---|---|")
    pts = np.array([R(f"{m}_{v}", C12).mean() for m in F.MEMS])
    pr = (-pts).argsort().argsort() + 1
    for i, m in enumerate(F.MEMS):
        say(f"| {F.NAME[m]} | {pr[i]} | " + " | ".join(f"{x / B:.2f}" for x in ranks[v][i]) + " |")
tau = np.array(tau)
say(f"\nKendall tau between the PPO and DC-λ rankings over resamples: median {np.median(tau):.2f}, "
    f"95% range [{np.percentile(tau, 2.5):.2f}, {np.percentile(tau, 97.5):.2f}], P(tau < 1) = {np.mean(tau < 0.999):.2f}")
gi = F.MEMS.index("gtrxl")
say(f"P(GTrXL ranks 5th under PPO) = {ranks[PPO][gi, 4] / B:.2f}; P(GTrXL ranks 1st or 2nd under DC-λ) = "
    f"{(ranks[BOTH][gi, 0] + ranks[BOTH][gi, 1]) / B:.2f}")

# reference rates for complete rank agreement: two independent resamples of the same version
rng2 = np.random.default_rng(11)


def _rank(v):
    return tuple((-np.array([R(f"{m}_{v}", C12)[rng2.integers(0, 5, 5)].mean() for m in F.MEMS])).argsort().argsort())


agree = {"PPO vs DC-λ": 0, "PPO vs PPO": 0, "DC-λ vs DC-λ": 0}
for _ in range(B):
    a, b, c, d = _rank(PPO), _rank(BOTH), _rank(PPO), _rank(BOTH)
    agree["PPO vs DC-λ"] += a == b
    agree["PPO vs PPO"] += a == c
    agree["DC-λ vs DC-λ"] += b == d
say("\nComplete agreement of the five-network ranking between two independent seed resamples "
    f"({B} pairs): " + ", ".join(f"{k} {v / B:.3f}" for k, v in agree.items()))

# all ten pairwise differences in DC-λ gain, Welch intervals, Holm over the ten pairs
pairs = list(itertools.combinations(F.MEMS, 2))
pw = [F.welch([R(f"{x}_{BOTH}", C12), R(f"{x}_ppo", C12), R(f"{y}_{BOTH}", C12), R(f"{y}_ppo", C12)],
              [1, -1, -1, 1])[:4] for x, y in pairs]
praw = np.array([w[3] for w in pw])
padj = np.empty(len(praw))
run = 0.0
for i, j in enumerate(praw.argsort()):
    run = max(run, min(1.0, (len(praw) - i) * praw[j]))
    padj[j] = run
say("\nPairwise differences in DC-λ gain (row − column network; Welch 95%; Holm over 10 pairs):\n")
say("| pair | difference | p | Holm p |")
say("|---|---|---|---|")
for (x, y), w, pa in zip(pairs, pw, padj):
    say(f"| {F.NAME[x]} − {F.NAME[y]} | {fmt(*w[:3])} | {w[3]:.3f} | {pa:.3f} |")

# ---------------------------------------------------------------------------------------------------- B7
say("\n## B7 Interaction on the fraction of victims confirmed\n")
for key in ("12m", "std", "long", "a15"):
    name, cs = ("12 m area, all (40)", C12) if key == "12m" else F.SETS[key]
    rows = []
    for n in F.NETS:
        a, b = R(f"{n}_ppo", cs, "victims_found_frac"), R(f"{n}_{BOTH}", cs, "victims_found_frac")
        rows.append(f"{F.NAME[n]} {a.mean():.3f} -> {b.mean():.3f}")
    pr = [per_I(m, cs, "victims_found_frac") for m in F.MEMS]
    adj = holm([x[3] for x in pr])
    say(f"- {name}: " + "; ".join(rows))
    say(f"  - mean I {fmt(*mean_I(cs, 'victims_found_frac')[:3])}; vs C {fmt(*mean_I(cs, 'victims_found_frac', ctrl=CTRL['C (MLP + true position)'])[:3])}; "
        "per network: " + "; ".join(f"{F.NAME[m]} {fmt(*x[:3], d=2)} (Holm p {a:.2g})" for m, x, a in zip(F.MEMS, pr, adj)))

# ---------------------------------------------------------------------------------------------------- B8
say("\n## B8 Test protocol and out-of-area rate (12 m area, 40 conditions; same policies, layouts and seeds)\n")
say("Out-of-area includes rising above the 5 m ceiling. The difference without minus with the altitude limit "
    "approximates the ceiling exits the limit prevented (episodes that continue may still end later for another reason). "
    "Limiter activations themselves were not logged.\n")
say("| network | version | out of area, no limit | with limit | difference | success, no limit | with limit |")
say("|---|---|---|---|---|---|---|")
for n in F.NETS:
    for v in F.VERS:
        o0, o1 = R(f"{n}_{v}", C12, "out_of_bounds_rate", src="original"), R(f"{n}_{v}", C12, "out_of_bounds_rate")
        s0, s1 = R(f"{n}_{v}", C12, src="original"), R(f"{n}_{v}", C12)
        say(f"| {F.NAME[n]} | {F.VNAME[v]} | {o0.mean():.3f} | {o1.mean():.3f} | {o0.mean() - o1.mean():+.3f} | "
            f"{s0.mean():.3f} | {s1.mean():.3f} |")

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
open(args.out, "w").write("\n".join(L) + "\n")
print(f"wrote {args.out}")
