"""Results of the control set 4 experiment (scripts/uav_research/run_controls_4.sh):
GRU fed the same onboard position estimate as control E (last fix + integrated noisy velocity), PPO and DC-lambda.

    python scripts/uav_research/controls_numbers_4.py --out <paper dir>/NUMBERS_controls_4.md

Conventions as controls_numbers_3.py (main protocol, test seed 6, 512 episodes, run score = mean over the
condition set, 5 seeds per cell, 95% Welch t intervals over seeds, `*` = interval excludes 0). Sections:
  S0 protocol check and completeness
  S1 success: GRU+E next to GRU, E (MLP+estimate), C (MLP+true position), MLP; contrasts and interactions
  S2 failure modes
  S3 learning rate / noise std / training success (TensorBoard)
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

R4DIR = os.path.join(F.ROOT, "logs", "eval", "test_controls_4", "testseed6")
F.D["round3"] = F.load(os.path.join(F.ROOT, "logs", "eval", "test_controls_3", "testseed6"))
F.D["round4"] = F.load(R4DIR)
BOTH = "dualclip_lamsched"
SETS = [("12 m area, all (40)", F.STD + F.LONG), ("standard missions (14)", F.STD),
        ("long missions (26)", F.LONG), ("15 m area (6)", F.A15)]
SRC = defaultdict(lambda: "limiter")
SRC.update({"mlp_ppo_estpos": "round3", f"mlp_{BOTH}_estpos": "round3",
            "gru_ppo_estpos": "round4", f"gru_{BOTH}_estpos": "round4"})
GE = ("gru_ppo_estpos", f"gru_{BOTH}_estpos")
CELLS = {"GRU": ("gru_ppo", f"gru_{BOTH}"), "GRU+E": GE, "E (MLP+est.)": ("mlp_ppo_estpos", f"mlp_{BOTH}_estpos"),
         "C (MLP+true pos.)": ("mlp_ppo_privpos", f"mlp_{BOTH}_privpos"), "MLP": ("mlp_ppo", f"mlp_{BOTH}")}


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


def W(groups, weights, d=3):
    e, lo, hi, p = F.welch(groups, weights)
    return f"{fmt(e, lo, hi, d)}, p = {p:.2g}"


L = []
say = L.append
say("# Control set 4: GRU fed the onboard position estimate (scripts/uav_research/controls_numbers_4.py)\n")
say("Main protocol (altitude limit 4.9 m), test seed 6, 512 episodes per condition and policy. A run's score is its "
    "mean over the condition set; 5 seeds per cell; 95% Welch t intervals over seeds; `*` = interval excludes 0.\n")

say("## S0 Protocol check and completeness\n")
bad, n_chk = [], 0
for f in glob.glob(os.path.join(R4DIR, "*", "*.csv")):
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
for cell in GE:
    say(f"- {cell}: {sum(have(cell, [c]) for c in F.ALL)}/46 conditions with 5 seeds")
if not all(have(c, F.ALL) for c in GE):
    raise SystemExit("\n".join(L) + "\nround-4 results incomplete")

say("\n## S1 Success\n")
say("| set | " + " | ".join(f"{k} PPO / DC-λ" for k in CELLS) + " |")
say("|---|" + "---|" * len(CELLS))
for name, cs in SETS:
    say(f"| {name} | " + " | ".join(f"{R(a, cs).mean():.3f} / {R(b, cs).mean():.3f}" for a, b in CELLS.values()) + " |")
say("\nTable row GRU+E (mean ± sd over seeds, PPO & DC-λ per set): " + " & ".join(
    f"{R(c, cs).mean():.3f}$\\pm${R(c, cs).std(ddof=1):.3f}" for _, cs in SETS for c in GE))
cs40 = F.STD + F.LONG
say("\nper-seed GRU+E (12 m, 40): PPO " + ", ".join(f"{x:.3f}" for x in R(GE[0], cs40))
    + "; DC-λ " + ", ".join(f"{x:.3f}" for x in R(GE[1], cs40)))

g, e_, c_, m_ = CELLS["GRU"], CELLS["E (MLP+est.)"], CELLS["C (MLP+true pos.)"], CELLS["MLP"]
for name, cs in SETS:
    say(f"\n### {name}\n")
    for scale, tf, d in (("success", None, 3), ("log-odds", logit, 2)):
        r = lambda c: R(c, cs, tf=tf)  # noqa: E731
        say(f"**{scale}**")
        say(f"- GRU+E gain (DC-λ − PPO): {W([r(GE[1]), r(GE[0])], [1, -1], d)}")
        say(f"- GRU gain: {W([r(g[1]), r(g[0])], [1, -1], d)}; E gain: {W([r(e_[1]), r(e_[0])], [1, -1], d)}; "
            f"MLP gain: {W([r(m_[1]), r(m_[0])], [1, -1], d)}")
        for v, i in (("PPO", 0), ("DC-λ", 1)):
            say(f"- {v}: GRU+E − E {W([r(GE[i]), r(e_[i])], [1, -1], d)}; GRU+E − GRU {W([r(GE[i]), r(g[i])], [1, -1], d)}; "
                f"GRU+E − C {W([r(GE[i]), r(c_[i])], [1, -1], d)}")
        say(f"- interaction GRU+E vs E (both given the estimate): {W([r(GE[1]), r(GE[0]), r(e_[1]), r(e_[0])], [1, -1, -1, 1], d)}")
        say(f"- interaction GRU+E vs MLP: {W([r(GE[1]), r(GE[0]), r(m_[1]), r(m_[0])], [1, -1, -1, 1], d)}")
        say(f"- interaction GRU vs E (control set 3, for reference): {W([r(g[1]), r(g[0]), r(e_[1]), r(e_[0])], [1, -1, -1, 1], d)}")
        say(f"- interaction GRU vs MLP (main, for reference): {W([r(g[1]), r(g[0]), r(m_[1]), r(m_[0])], [1, -1, -1, 1], d)}")
        say(f"- GRU+E gain − GRU gain (does the estimate change the DC-λ effect?): "
            f"{W([r(GE[1]), r(GE[0]), r(g[1]), r(g[0])], [1, -1, -1, 1], d)}")

say("\n## S2 Failure modes (12 m, 40)\n")
for met, lab in (("collision_rate", "collision"), ("out_of_bounds_rate", "out of area"),
                 ("battery_depleted_rate", "battery"), ("victims_found_frac", "victims confirmed"),
                 ("coverage_frac", "coverage")):
    say(f"- {lab}: " + "; ".join(f"{k} {R(a, cs40, met).mean():.3f}/{R(b, cs40, met).mean():.3f}"
                                 for k, (a, b) in CELLS.items())
        + f"; GRU+E DC-λ − PPO {fmt(*F.welch([R(GE[1], cs40, met), R(GE[0], cs40, met)], [1, -1])[:3])}"
        + f"; GRU+E − E (DC-λ) {fmt(*F.welch([R(GE[1], cs40, met), R(e_[1], cs40, met)], [1, -1])[:3])}")

say("\n## S3 Learning rate, noise std and training success (TensorBoard)\n")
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
        # finished = final checkpoint present, or (training logs without checkpoints) logged up to iteration 1499
        if not (os.path.exists(os.path.join(d, "model_1499.pt")) or max(byt.get("Loss/learning_rate", {}), default=-1) >= 1499):
            continue
        for tag, v in byt.items():
            out[tag].append(np.array([v[k] for k in sorted(v)]))
    return out


late, early, fin = slice(-300, None), slice(0, 300), slice(-50, None)
for exp in ("sar_arena12_gru_ppo", f"sar_arena12_gru_{BOTH}", "sar_arena12estpos_gru_ppo", f"sar_arena12estpos_gru_{BOTH}",
            "sar_arena12estpos_mlp_ppo", f"sar_arena12estpos_mlp_{BOTH}"):
    tb = tb_runs(exp)
    if not tb["Loss/learning_rate"]:
        say(f"- {exp}: no finished runs")
        continue
    med = lambda tag, sl: np.median([r[sl].mean() for r in tb[tag]])  # noqa: E731
    say(f"- {exp} ({len(tb['Loss/learning_rate'])} runs): lr {med('Loss/learning_rate', early):.1e} / "
        f"{med('Loss/learning_rate', late):.1e}, noise {med('Policy/mean_noise_std', fin):.2f}, "
        f"train success {med('Metrics/success_rate', fin):.3f}")

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
open(args.out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
