"""Results of the control set 2 experiments (scripts/uav_research/run_controls_2.sh).

    python scripts/uav_research/controls_numbers_2.py --out <paper dir>/NUMBERS_controls_2.md

Same data conventions as controls_numbers_1.py / paper_numbers_arena12.py: main protocol (altitude limit 4.9 m),
test seed 6, 512 episodes per condition and policy; a run's score is its mean over the condition set; 5 seeds per
cell; 95% Welch t intervals over seeds (`*` = interval excludes 0); shares with a percentile bootstrap over seeds.
Sections:
  R0 protocol check (the new results use the same overrides as the limiter re-test)
  R1 GTrXL with noise floor 0.5 under PPO (arm ppo_floor05), next to the GRU / LSTM floor cells
  R2 GRU / LSTM with noise floor 0.5 at PPO's learning rate (arm ppo_floor05_lrreplay)
  R3 learning rate and noise std of the new runs (TensorBoard)
  R4 frame-stacked MLP (120 frames = 6 s) under PPO and DC-lambda as the memoryless control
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
ap.add_argument("--tb", default=os.path.join(F.ROOT, "logs/analysis/paper_figures"))
args = ap.parse_args()

R2DIR = os.path.join(F.ROOT, "logs", "eval", "test_controls_2", "testseed6")
F.D["round2"] = F.load(R2DIR)
L = []
say = L.append
BOTH, PPO = "dualclip_lamsched", "ppo"
SETS = [("12 m area, all (40)", F.STD + F.LONG), ("standard missions (14)", F.STD),
        ("long missions (26)", F.LONG), ("15 m area (6)", F.A15)]
# where each cell lives
SRC = defaultdict(lambda: "limiter")
SRC.update({"gtrxl_ppo_floor05": "round2", "gru_ppo_floor05_lrreplay": "round2",
            "lstm_ppo_floor05_lrreplay": "round2", "mlp_ppo_fs120": "round2", f"mlp_{BOTH}_fs120": "round2"})
for n in ("mlp", "gru", "lstm"):
    SRC[f"{n}_ppo_floor05"] = "limiter" # controls re-tested with the limiter live in controls.csv


def fmt(v, lo, hi, d=3):
    return f"{v:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]{'*' if lo > 0 or hi < 0 else ''}"


def logit(p):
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


say("# Control set 2: new experiments (scripts/uav_research/controls_numbers_2.py)\n")
say("Main protocol (altitude limit 4.9 m), test seed 6, 512 episodes per condition and policy. A run's score is its "
    "mean over the condition set; 5 seeds per cell; 95% Welch t intervals over seeds; `*` = interval excludes 0. "
    "Shares: percentile bootstrap over seeds (2000 resamples).\n")

# ---------------------------------------------------------------------------------------------------- R0
say("## R0 Protocol check\n")
bad, n_chk = [], 0
for f in glob.glob(os.path.join(R2DIR, "*", "*.csv")):
    c = os.path.basename(os.path.dirname(f))
    ref = os.path.join(F.LIMIT, "testseed6", c, "gru.csv")
    rows = list(csv.DictReader(open(f)))
    if not rows or not os.path.exists(ref):
        continue
    r0 = next(csv.DictReader(open(ref)))
    for r in rows:
        n_chk += 1
        if (r["env_overrides"], r["episodes"]) != (r0["env_overrides"], r0["episodes"]):
            bad.append((c, r["cell"], r["seed"]))
say(f"- {n_chk} result rows compared with the limiter re-test of the same condition: "
    f"{'all identical overrides and 512 episodes' if not bad else f'{len(bad)} MISMATCHES: {bad[:5]}'}")
for cell in ("gtrxl_ppo_floor05", "gru_ppo_floor05_lrreplay", "lstm_ppo_floor05_lrreplay", "mlp_ppo_fs120",
             f"mlp_{BOTH}_fs120"):
    k = sum(have(cell, [c]) for c in F.ALL)
    say(f"- {cell}: {k}/46 conditions with 5 seeds")


# ---------------------------------------------------------------------------------------------------- R1 / R2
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


say("\n## R1 Noise floor 0.5 under PPO, all networks with a floor cell (KL-adaptive learning rate as in the grid)\n")
for n in ("gtrxl", "gru", "lstm"):
    floor_block(n, f"{n}_ppo_floor05", f"{F.NAME[n]}, floor 0.5 ({'new' if n == 'gtrxl' else 'grid control, for reference'})")

say("\n## R2 Noise floor 0.5 at PPO's learning rate (replayed median PPO learning rate, fixed schedule)\n")
for n in ("gru", "lstm"):
    floor_block(n, f"{n}_ppo_floor05_lrreplay", f"{F.NAME[n]}, floor 0.5 with PPO's learning rate")
    say("\nfloor at PPO's learning rate − floor with its own (adaptive) learning rate:")
    for name, cs in SETS:
        if have(f"{n}_ppo_floor05_lrreplay", cs):
            say(f"- {name}: {fmt(*F.welch([R(f'{n}_ppo_floor05_lrreplay', cs), R(f'{n}_ppo_floor05', cs)], [1, -1])[:3])}")

# ---------------------------------------------------------------------------------------------------- R3
say("\n## R3 Learning rate and noise std of the new runs (TensorBoard)\n")
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402


def tb_runs(exp):
    out = defaultdict(list)
    for d in sorted(glob.glob(os.path.join(F.LOGS, exp, "*_s[1-5]"))):
        byt = defaultdict(dict)
        for ev in sorted(glob.glob(os.path.join(d, "events.out.tfevents.*"))):
            ea = EventAccumulator(ev, size_guidance={"scalars": 0})
            ea.Reload()
            for tag in ("Loss/learning_rate", "Policy/mean_noise_std", "Metrics/success_rate"):
                if tag in ea.Tags()["scalars"]:
                    byt[tag].update({x.step: x.value for x in ea.Scalars(tag)})
        for tag, v in byt.items():
            out[tag].append(np.array([v[k] for k in sorted(v)]))
    return out


tb = F.load_tb(args.tb)
NEW = {"gtrxl_ppo_floor05": "sar_arena12_gtrxl_ppo_floor05",
       "gru_ppo_floor05_lrreplay": "sar_arena12_gru_ppo_floor05_lrreplay",
       "lstm_ppo_floor05_lrreplay": "sar_arena12_lstm_ppo_floor05_lrreplay",
       "mlp_ppo_fs120": "sar_arena12fs120_mlp_ppo", f"mlp_{BOTH}_fs120": f"sar_arena12fs120_mlp_{BOTH}"}
for k, exp in NEW.items():
    tb[k] = tb_runs(exp)


def med(cell, tag, sl):
    return np.median([r[sl].mean() for r in tb[cell][tag]])


late, early, fin = slice(-300, None), slice(0, 300), slice(-50, None)
say("Learning rate: median over seeds of the mean over iterations 1-300 / last 300. Noise: median over seeds of "
    "the mean of the last 50 iterations.\n")
for n, cells in (("gtrxl", ("ppo", "ppo_floor05", BOTH)), ("gru", ("ppo", "ppo_floor05", "ppo_floor05_lrreplay", BOTH)),
                 ("lstm", ("ppo", "ppo_floor05", "ppo_floor05_lrreplay", BOTH)), ("mlp", ("ppo", BOTH))):
    say(f"- {F.NAME[n]}: " + "; ".join(
        f"{c}: lr {med(f'{n}_{c}', 'Loss/learning_rate', early):.1e} / {med(f'{n}_{c}', 'Loss/learning_rate', late):.1e}"
        f" (late ×{med(f'{n}_{c}', 'Loss/learning_rate', late) / med(f'{n}_ppo', 'Loss/learning_rate', late):.2f} of PPO),"
        f" noise {med(f'{n}_{c}', 'Policy/mean_noise_std', fin):.2f}" for c in cells))
for v in ("ppo", BOTH):
    c = f"mlp_{v}_fs120"
    if tb[c]["Loss/learning_rate"]:
        say(f"- MLP-FS120 {v}: lr {med(c, 'Loss/learning_rate', early):.1e} / {med(c, 'Loss/learning_rate', late):.1e}, "
            f"noise {med(c, 'Policy/mean_noise_std', fin):.2f}, train success (last 50) "
            f"{med(c, 'Metrics/success_rate', fin):.3f}")
for n in ("gru", "lstm"):  # replay check: per-iteration log ratio of the replayed lr to the PPO median schedule
    sched = np.load(os.path.join(F.ROOT, "source/isaaclab_tasks/isaaclab_tasks/direct/uav_sar/agents/lr_replay_arena12",
                                 f"{n}_ppo_median_lr.npy"))
    rr = [r[: sched.size] for r in tb[f"{n}_ppo_floor05_lrreplay"]["Loss/learning_rate"]]
    dev = max(np.abs(np.log(r / sched[: r.size])).max() for r in rr)
    say(f"- replay check {F.NAME[n]}: largest |log(lr_run / lr_schedule)| over all iterations and seeds = {dev:.2e}")

# ---------------------------------------------------------------------------------------------------- R4
say("\n## R4 Frame-stacked MLP (120 frames, 6 s) as the memoryless control\n")
FS = ("mlp_ppo_fs120", f"mlp_{BOTH}_fs120")
CTRLS = {"MLP": ("mlp_ppo", f"mlp_{BOTH}"), "MLP-FS120": FS,
         "MLP + true position": ("mlp_ppo_privpos", f"mlp_{BOTH}_privpos")}
if not all(have(c, F.ALL) for c in FS):
    say("**frame-stacked MLP results incomplete; section skipped**")
else:
    say("| set | MLP PPO / DC-λ | MLP-FS120 PPO / DC-λ | FS120 DC-λ − PPO | FS120 − MLP (PPO) | "
        "memory mean PPO / DC-λ |")
    say("|---|---|---|---|---|---|")
    for name, cs in SETS:
        a, b = R(FS[0], cs), R(FS[1], cs)
        say(f"| {name} | {R('mlp_ppo', cs).mean():.3f} / {R(f'mlp_{BOTH}', cs).mean():.3f} | {a.mean():.3f} / "
            f"{b.mean():.3f} | {fmt(*F.welch([b, a], [1, -1])[:3])} | {fmt(*F.welch([a, R('mlp_ppo', cs)], [1, -1])[:3])} | "
            f"{np.mean([R(f'{m}_ppo', cs).mean() for m in F.MEMS]):.3f} / "
            f"{np.mean([R(f'{m}_{BOTH}', cs).mean() for m in F.MEMS]):.3f} |")
    say("\nTable I row (mean ± sd over seeds, PPO & DC-λ per set): " + " & ".join(
        f"{R(c, cs).mean():.3f}$\\pm${R(c, cs).std(ddof=1):.3f}" for _, cs in SETS for c in FS))
    say("\nper-seed FS120 scores (12 m, 40): PPO " + ", ".join(f"{x:.3f}" for x in R(FS[0], F.STD + F.LONG))
        + "; DC-λ " + ", ".join(f"{x:.3f}" for x in R(FS[1], F.STD + F.LONG)))
    for name, cs in SETS:
        say(f"\n### Interaction against each memoryless control, {name}\n")
        for lab, ctrl in CTRLS.items():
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
    cs = F.STD + F.LONG
    say("\n### Failure modes of the frame-stacked MLP (12 m, 40)\n")
    for met, lab in (("collision_rate", "collision"), ("out_of_bounds_rate", "out of area"),
                     ("victims_found_frac", "victims confirmed")):
        a, b = R(FS[0], cs, met), R(FS[1], cs, met)
        say(f"- {lab}: MLP PPO {R('mlp_ppo', cs, met).mean():.3f}, FS120 PPO {a.mean():.3f}, FS120 DC-λ {b.mean():.3f}; "
            f"FS120 DC-λ − PPO {fmt(*F.welch([b, a], [1, -1])[:3])}")
    # interaction on the out-of-area rate and on victims confirmed against FS120
    for met in ("out_of_bounds_rate", "victims_found_frac"):
        g, w = [], []
        for m in F.MEMS:
            g += [R(f"{m}_{BOTH}", cs, met), R(f"{m}_ppo", cs, met)]
            w += [0.2, -0.2]
        say(f"- mean I on {met} vs MLP-FS120: {fmt(*F.welch(g + [R(FS[1], cs, met), R(FS[0], cs, met)], w + [-1, 1])[:3])}")

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
open(args.out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
