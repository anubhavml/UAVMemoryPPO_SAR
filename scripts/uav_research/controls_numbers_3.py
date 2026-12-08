"""Results of the control set 3 experiments (scripts/uav_research/run_controls_3.sh).

    python scripts/uav_research/controls_numbers_3.py --out <paper dir>/NUMBERS_controls_3.md

Same data conventions as controls_numbers_2.py: main protocol (altitude limit 4.9 m), test seed 6, 512 episodes per
condition and policy; a run's score is its mean over the condition set; 5 seeds per cell; 95% Welch t intervals over
seeds (`*` = interval excludes 0); shares with a percentile bootstrap over seeds. Sections:
  S0 protocol check and completeness
  S1 estimator-fed memoryless MLP (control E: last fix + integrated noisy velocity) under PPO and DC-lambda,
     with the interaction against every memoryless reference (MLP, B, C, D, E)
  S2 noise floor 0.5 under PPO for xLSTM and Mamba (arm ppo_floor05), next to the other floor cells
  S3 learning rate / noise std / training success of the new runs (TensorBoard)
  S4 linear probe of position and of the displacement since the last fix (probe_memory.py, nominal condition)
Sections whose data are incomplete are skipped with a note, so the script can be run while the launcher works.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import make_arena12_figures as F  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args()

R3 = os.path.join(F.ROOT, "logs", "eval", "test_controls_3")
R3DIR = os.path.join(R3, "testseed6")
F.D["round2"] = F.load(os.path.join(F.ROOT, "logs", "eval", "test_controls_2", "testseed6"))
F.D["round3"] = F.load(R3DIR) if os.path.isdir(R3DIR) else {}
L = []
say = L.append
BOTH = "dualclip_lamsched"
SETS = [("12 m area, all (40)", F.STD + F.LONG), ("standard missions (14)", F.STD),
        ("long missions (26)", F.LONG), ("15 m area (6)", F.A15)]
SRC = defaultdict(lambda: "limiter")
SRC.update({"gtrxl_ppo_floor05": "round2", "gru_ppo_floor05_lrreplay": "round2", "lstm_ppo_floor05_lrreplay": "round2",
            "mlp_ppo_fs120": "round2", f"mlp_{BOTH}_fs120": "round2",
            "xlstm_ppo_floor05": "round3", "mamba_ppo_floor05": "round3",
            "mlp_ppo_estpos": "round3", f"mlp_{BOTH}_estpos": "round3"})
EST = ("mlp_ppo_estpos", f"mlp_{BOTH}_estpos")
CTRLS = {"MLP": ("mlp_ppo", f"mlp_{BOTH}"), "B (wide MLP)": ("mlpwide_ppo", f"mlpwide_{BOTH}"),
         "C (true position)": ("mlp_ppo_privpos", f"mlp_{BOTH}_privpos"),
         "D (frame-stacked, 6 s)": ("mlp_ppo_fs120", f"mlp_{BOTH}_fs120"), "E (estimator-fed)": EST}


def fmt(v, lo, hi, d=3):
    return f"{v:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]{'*' if lo > 0 or hi < 0 else ''}"


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def have(cell, cs):
    return F.have(SRC[cell], cell, cs)


def R(cell, cs, m="success_rate", tf=None):
    x = F.runs(SRC[cell], cell, cs, m)
    return tf(x) if tf else x


def share(p_, fl, b, reps=F.REPS):
    rng = np.random.default_rng(0)
    sh = []
    for _ in range(reps):
        pp, ff, bb = (x[rng.integers(0, 5, 5)].mean() for x in (p_, fl, b))
        if abs(bb - pp) > 1e-6:
            sh.append((ff - pp) / (bb - pp))
    return (fl.mean() - p_.mean()) / (b.mean() - p_.mean()), np.percentile(sh, 2.5), np.percentile(sh, 97.5)


def holm(ps):
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


say("# Control set 3: new experiments (scripts/uav_research/controls_numbers_3.py)\n")
say("Main protocol (altitude limit 4.9 m), test seed 6, 512 episodes per condition and policy. A run's score is its "
    "mean over the condition set; 5 seeds per cell; 95% Welch t intervals over seeds; `*` = interval excludes 0. "
    "Shares: percentile bootstrap over seeds (2000 resamples).\n")

# ---------------------------------------------------------------------------------------------------- S0
say("## S0 Protocol check and completeness\n")
bad, n_chk = [], 0
for f in glob.glob(os.path.join(R3DIR, "*", "*.csv")):
    c = os.path.basename(os.path.dirname(f))
    ref = os.path.join(F.LIMIT, "testseed6", c, "gru.csv")
    if not os.path.exists(ref):
        continue
    r0 = next(csv.DictReader(open(ref)))
    for r in csv.DictReader(open(f)):
        n_chk += 1
        if (r["env_overrides"], r["episodes"]) != (r0["env_overrides"], r0["episodes"]):
            bad.append((c, r["cell"], r["seed"]))
say(f"- {n_chk} result rows compared with the limiter re-test of the same condition: "
    f"{'all identical overrides and 512 episodes' if not bad else f'{len(bad)} MISMATCHES: {bad[:5]}'}")
for cell in ("xlstm_ppo_floor05", "mamba_ppo_floor05", *EST):
    say(f"- {cell}: {sum(have(cell, [c]) for c in F.ALL)}/46 conditions with 5 seeds")

# ---------------------------------------------------------------------------------------------------- S1
say("\n## S1 Estimator-fed memoryless MLP (control E)\n")
if not all(have(c, F.ALL) for c in EST):
    say("**estimator-fed MLP results incomplete; section skipped**")
else:
    say("| set | MLP PPO / DC-λ | E PPO / DC-λ | E DC-λ − PPO | C PPO / DC-λ | E − C (PPO) | memory mean PPO / DC-λ |")
    say("|---|---|---|---|---|---|---|")
    for name, cs in SETS:
        a, b = R(EST[0], cs), R(EST[1], cs)
        c0, c1 = R("mlp_ppo_privpos", cs), R(f"mlp_{BOTH}_privpos", cs)
        say(f"| {name} | {R('mlp_ppo', cs).mean():.3f} / {R(f'mlp_{BOTH}', cs).mean():.3f} | {a.mean():.3f} / "
            f"{b.mean():.3f} | {fmt(*F.welch([b, a], [1, -1])[:3])} | {c0.mean():.3f} / {c1.mean():.3f} | "
            f"{fmt(*F.welch([a, c0], [1, -1])[:3])} | "
            f"{np.mean([R(f'{m}_ppo', cs).mean() for m in F.MEMS]):.3f} / "
            f"{np.mean([R(f'{m}_{BOTH}', cs).mean() for m in F.MEMS]):.3f} |")
    say("\nTable I row (mean ± sd over seeds, PPO & DC-λ per set): " + " & ".join(
        f"{R(c, cs).mean():.3f}$\\pm${R(c, cs).std(ddof=1):.3f}" for _, cs in SETS for c in EST))
    cs40 = F.STD + F.LONG
    say("\nper-seed E scores (12 m, 40): PPO " + ", ".join(f"{x:.3f}" for x in R(EST[0], cs40))
        + "; DC-λ " + ", ".join(f"{x:.3f}" for x in R(EST[1], cs40)))
    e, lo, hi, p = F.welch([R(EST[1], cs40, tf=logit), R(EST[0], cs40, tf=logit)], [1, -1])
    say(f"\nE log-odds gain DC-λ − PPO (12 m, 40): {fmt(e, lo, hi, 2)}, p = {p:.2g}")
    say("\nE gain against the memory networks' gains (12 m, 40), success: "
        + "; ".join(f"{F.NAME[m]} gain {fmt(*F.welch([R(f'{m}_{BOTH}', cs40), R(f'{m}_ppo', cs40)], [1, -1])[:3], d=2)}"
                    for m in F.MEMS))
    for name, cs in SETS:
        say(f"\n### Interaction against each memoryless reference, {name}\n")
        for lab, ctrl in CTRLS.items():
            if not all(have(c, cs) for c in ctrl):
                say(f"- vs {lab}: missing")
                continue
            for scale, tf in (("success", None), ("log-odds", logit)):
                g, w = [], []
                for m in F.MEMS:
                    g += [R(f"{m}_{BOTH}", cs, tf=tf), R(f"{m}_ppo", cs, tf=tf)]
                    w += [0.2, -0.2]
                e, lo, hi, p = F.welch(g + [R(ctrl[1], cs, tf=tf), R(ctrl[0], cs, tf=tf)], w + [-1, 1])
                per = [F.welch([R(f"{m}_{BOTH}", cs, tf=tf), R(f"{m}_ppo", cs, tf=tf), R(ctrl[1], cs, tf=tf),
                                R(ctrl[0], cs, tf=tf)], [1, -1, -1, 1]) for m in F.MEMS]
                adj = holm([x[3] for x in per])
                say(f"- vs {lab}, {scale}: mean I {fmt(e, lo, hi)}, p = {p:.2g}; per network (Holm p): " + "; ".join(
                    f"{F.NAME[m]} {fmt(*x[:3], d=2)} ({a:.2g})" for m, x, a in zip(F.MEMS, per, adj)))
    say("\n### Failure modes (12 m, 40)\n")
    for met, lab in (("collision_rate", "collision"), ("out_of_bounds_rate", "out of area"),
                     ("victims_found_frac", "victims confirmed"), ("coverage_frac", "coverage")):
        a, b = R(EST[0], cs40, met), R(EST[1], cs40, met)
        say(f"- {lab}: MLP PPO {R('mlp_ppo', cs40, met).mean():.3f}, C PPO {R('mlp_ppo_privpos', cs40, met).mean():.3f}, "
            f"E PPO {a.mean():.3f}, E DC-λ {b.mean():.3f}; E DC-λ − PPO {fmt(*F.welch([b, a], [1, -1])[:3])}")
    for met in ("out_of_bounds_rate", "victims_found_frac"):
        g, w = [], []
        for m in F.MEMS:
            g += [R(f"{m}_{BOTH}", cs40, met), R(f"{m}_ppo", cs40, met)]
            w += [0.2, -0.2]
        say(f"- mean I on {met} vs E: {fmt(*F.welch(g + [R(EST[1], cs40, met), R(EST[0], cs40, met)], w + [-1, 1])[:3])}")
    no_fix = [c for c in cs40 if "position_fix_interval=1 " in F.D["limiter"][("gru_ppo", c)][1]["env_overrides"] + " "]
    if no_fix:
        say(f"\nconditions without fixes ({', '.join(no_fix)}): E PPO {R(EST[0], no_fix).mean():.3f}, "
            f"E DC-λ {R(EST[1], no_fix).mean():.3f}")


# ---------------------------------------------------------------------------------------------------- S2
def floor_block(n, fcell, title):
    say(f"\n### {title}\n")
    say("| set | PPO | floor cell | DC-λ | floor − PPO | floor − DC-λ | share of DC-λ gain | "
        "I_floor = (floor − PPO)_net − (floor − PPO)_MLP |")
    say("|---|---|---|---|---|---|---|---|")
    for name, cs in SETS:
        if not (have(fcell, cs) and have(f"{n}_ppo", cs)):
            say(f"| {name} | missing |||||||")
            continue
        p_, fl, b = R(f"{n}_ppo", cs), R(fcell, cs), R(f"{n}_{BOTH}", cs)
        mp, mf = R("mlp_ppo", cs), R("mlp_ppo_floor05", cs)
        sh = share(p_, fl, b)
        say(f"| {name} | {p_.mean():.3f} | {fl.mean():.3f} | {b.mean():.3f} | {fmt(*F.welch([fl, p_], [1, -1])[:3])} | "
            f"{fmt(*F.welch([fl, b], [1, -1])[:3])} | {sh[0]:.2f} [{sh[1]:.2f}, {sh[2]:.2f}] | "
            f"{fmt(*F.welch([fl, p_, mf, mp], [1, -1, -1, 1])[:3])} |")
    cs = F.STD + F.LONG
    if have(fcell, cs):
        e, lo, hi, p = F.welch([R(fcell, cs, tf=logit), R(f"{n}_ppo", cs, tf=logit)], [1, -1])
        say(f"\nlog-odds gain floor − PPO (12 m, 40): {fmt(e, lo, hi, 2)}, p = {p:.2g}")
        for met, lab in (("collision_rate", "collision"), ("out_of_bounds_rate", "out of area")):
            a, f_, b = R(f"{n}_ppo", cs, met), R(fcell, cs, met), R(f"{n}_{BOTH}", cs, met)
            say(f"- {lab}: PPO {a.mean():.3f}, floor {f_.mean():.3f}, DC-λ {b.mean():.3f}; floor − PPO "
                f"{fmt(*F.welch([f_, a], [1, -1])[:3])}")
        sd = [R(c, cs).std(ddof=1) for c in (f"{n}_ppo", fcell, f"{n}_{BOTH}")]
        say(f"- seed sd: PPO {sd[0]:.3f}, floor {sd[1]:.3f}, DC-λ {sd[2]:.3f}; per-seed floor scores "
            + ", ".join(f"{x:.3f}" for x in R(fcell, cs)))


say("\n## S2 Noise floor 0.5 under PPO for xLSTM and Mamba (KL-adaptive learning rate as in the grid)\n")
for n in ("xlstm", "mamba"):
    floor_block(n, f"{n}_ppo_floor05", f"{F.NAME[n]}, floor 0.5 (new)")
say("\n### Share of the DC-λ gain recovered by the floor, all five memory networks (12 m, 40)\n")
cs40 = F.STD + F.LONG
for n in F.MEMS:
    fc = f"{n}_ppo_floor05"
    if have(fc, cs40):
        p_, fl, b = R(f"{n}_ppo", cs40), R(fc, cs40), R(f"{n}_{BOTH}", cs40)
        sh = share(p_, fl, b)
        say(f"- {F.NAME[n]}: floor − PPO {fmt(*F.welch([fl, p_], [1, -1])[:3])}, floor − DC-λ "
            f"{fmt(*F.welch([fl, b], [1, -1])[:3])}, share {sh[0]:.2f} [{sh[1]:.2f}, {sh[2]:.2f}]")
    else:
        say(f"- {F.NAME[n]}: floor cell incomplete")

# ---------------------------------------------------------------------------------------------------- S3
say("\n## S3 Learning rate, noise std and training success of the new runs (TensorBoard)\n")
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402


def tb_runs(exp):
    out = defaultdict(list)
    for d in sorted(glob.glob(os.path.join(F.LOGS, exp, "*_s[1-5]"))):
        byt = defaultdict(dict)  # resumed runs: earlier parts sit in _resumed_parts; merge all by step
        seed = d.rsplit("_s", 1)[1]
        parts = sorted(glob.glob(os.path.join(F.LOGS, "_resumed_parts", exp, f"*_s{seed}*")))
        for ev in [ev for p_ in parts + [d] for ev in sorted(glob.glob(os.path.join(p_, "events.out.tfevents.*")))]:
            ea = EventAccumulator(ev, size_guidance={"scalars": 0})
            ea.Reload()
            for tag in ("Loss/learning_rate", "Policy/mean_noise_std", "Metrics/success_rate"):
                if tag in ea.Tags()["scalars"]:
                    byt[tag].update({x.step: x.value for x in ea.Scalars(tag)})
        # finished = final checkpoint present, or (training logs without checkpoints) logged up to iteration 1499
        if not (os.path.exists(os.path.join(d, "model_1499.pt")) or max(byt.get("Loss/learning_rate", {}), default=-1) >= 1499):
            continue
        for tag, v in byt.items():
            out[tag].append(np.array([v[k] for k in sorted(v)]))
    return out


late, early, fin = slice(-300, None), slice(0, 300), slice(-50, None)
say("Learning rate: median over seeds of the mean over iterations 1-300 / last 300. Noise and training success: "
    "median over seeds of the mean of the last 50 iterations.\n")
for exp in ("sar_arena12_xlstm_ppo", "sar_arena12_xlstm_ppo_floor05", f"sar_arena12_xlstm_{BOTH}",
            "sar_arena12_mamba_ppo", "sar_arena12_mamba_ppo_floor05", f"sar_arena12_mamba_{BOTH}",
            "sar_arena12_mlp_ppo", f"sar_arena12_mlp_{BOTH}", "sar_arena12privpos_mlp_ppo",
            f"sar_arena12privpos_mlp_{BOTH}", "sar_arena12estpos_mlp_ppo", f"sar_arena12estpos_mlp_{BOTH}"):
    tb = tb_runs(exp)
    if not tb["Loss/learning_rate"]:
        say(f"- {exp}: no finished runs")
        continue
    med = lambda tag, sl: np.median([r[sl].mean() for r in tb[tag]])  # noqa: E731
    say(f"- {exp} ({len(tb['Loss/learning_rate'])} runs): lr {med('Loss/learning_rate', early):.1e} / "
        f"{med('Loss/learning_rate', late):.1e}, noise {med('Policy/mean_noise_std', fin):.2f}, "
        f"train success {med('Metrics/success_rate', fin):.3f}")

# ---------------------------------------------------------------------------------------------------- S4
say("\n## S4 Linear probe of the policy features (nominal condition, 256 layouts, first 40 s, ridge, half the "
    "layouts for fitting and half for testing)\n")
PROBE = os.path.join(R3, "probe", "probe_nominal.csv")
rows = list(csv.DictReader(open(PROBE))) if os.path.exists(PROBE) else []
if len(rows) < 60:
    say(f"**probe incomplete ({len(rows)} of 60 policies); section skipped**")
else:
    P = defaultdict(list)
    for r in rows:
        P[(r["l2"], r["l1"])].append(r)
    cols = ("rmse_lastfix_gap", "rmse_head_in_gap", "r2_head_in_gap", "r2_disp_in_gap", "r2_disp_h1_gap")
    say("Gap = samples at least 1 s after the last position fix. rmse in metres; r2_disp = share of the variance of the "
        "displacement since the last fix explained by a linear read-out of the head input (memory output; raw "
        "observation for the MLP) or of the first hidden layer of the action head (h1, 128 values for every network).\n")
    say("| network | version | " + " | ".join(cols) + " |")
    say("|---|---|" + "---|" * len(cols))
    val = lambda n, v, c: np.array([float(r[c]) for r in P[(n, v)]])  # noqa: E731
    for n in F.NETS:
        for v in ("ppo", BOTH):
            say(f"| {F.NAME[n]} | {v} | " + " | ".join(f"{val(n, v, c).mean():.3f} ± {val(n, v, c).std(ddof=1):.3f}"
                                                       for c in cols) + " |")
    say("\nDC-λ − PPO per network (Welch over seeds):")
    for c in ("r2_disp_in_gap", "r2_disp_h1_gap", "rmse_head_in_gap"):
        say(f"- {c}: " + "; ".join(f"{F.NAME[n]} {fmt(*F.welch([val(n, BOTH, c), val(n, 'ppo', c)], [1, -1])[:3], d=3)}"
                                   for n in F.NETS))
    for c in ("r2_disp_h1_gap", "r2_disp_in_gap"):
        g, w = [], []
        for n in F.MEMS:
            g += [val(n, "ppo", c)]
            w += [0.2]
        say(f"- memory mean − MLP, PPO, {c}: {fmt(*F.welch(g + [val('mlp', 'ppo', c)], w + [-1])[:3])}")
        g = [val(n, BOTH, c) for n in F.MEMS]
        say(f"- memory mean − MLP, DC-λ, {c}: {fmt(*F.welch(g + [val('mlp', BOTH, c)], w + [-1])[:3])}")
    # relation to test success across the 50 memory policies
    succ, vers = {}, set()
    for n in F.MEMS:
        for v in ("ppo", BOTH):
            vers.update((r["run_dir"], v) for r in P[(n, v)])
            for r, s in zip(sorted(P[(n, v)], key=lambda r: int(r["seed"])), F.mat("limiter", f"{n}_{v}", cs40).mean(1)):
                succ[r["run_dir"]] = s
    for c in ("r2_disp_h1_gap", "r2_disp_in_gap"):
        x = np.array([float(r[c]) for r in rows if r["run_dir"] in succ])
        y = np.array([succ[r["run_dir"]] for r in rows if r["run_dir"] in succ])
        rho = np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]
        say(f"- Spearman rho between {c} and test success (12 m, 40) over the {len(x)} memory policies: {rho:+.2f}")
        for v in ("ppo", BOTH):  # within one PPO version (25 memory policies each)
            keep = [r for r in rows if r["run_dir"] in succ and (r["run_dir"], v) in vers]
            xv = np.array([float(r[c]) for r in keep])
            yv = np.array([succ[r["run_dir"]] for r in keep])
            rv = np.corrcoef(np.argsort(np.argsort(xv)), np.argsort(np.argsort(yv)))[0, 1]
            say(f"  - within {F.VNAME[v]} ({len(xv)} policies): {rv:+.2f}")

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
open(args.out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
