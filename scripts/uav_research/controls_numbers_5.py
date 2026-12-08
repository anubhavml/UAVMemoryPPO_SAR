"""Further analyses of the logged test results and training logs (no new training or testing).

    python scripts/uav_research/controls_numbers_5.py --out <dir>/NUMBERS_controls_5.md

Conventions as controls_numbers_1.py to controls_numbers_4.py (main protocol, test seed 6, 512 episodes per condition
and policy, run score = mean over the condition set, 5 seeds per cell, 95% Welch t intervals over seeds, `*` = interval
excludes 0). Sections:
  T1 mean interaction of the five memory networks on the log-odds scale against the MLP and the controls B, C, D, E,
     and GRU+E against E, per condition set
  T2 GRU+E against E: 90% interval of the interaction (equivalence bound) next to the GRU's interaction against E
  T3 KL-adaptive learning rate under the noise floor for all five memory networks (TensorBoard)
  T4 the 14 resumed grid runs and the interactions with these runs left out
  T5 interaction per condition in the three conditions with drifting odometry only
  T6 out-of-area exits and collisions per second of flight (time-normalised failure rates)
  T7 training diagnostics of the grid (TensorBoard, earlier parts of resumed runs merged): largest probability ratio
     per update and share of samples with the dual-clip bound active (PPO and DC-λ), and the final exploration noise
     of all four PPO versions
  T8 model sizes (parameter counts logged at the start of training, weights of each memory core, memory-state values
     from the logged network settings) and the factor by which DC-λ lowered the early KL-adaptive learning rate
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
import make_arena12_figures as F  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
args = ap.parse_args()

F.D["round2"] = F.load(os.path.join(F.ROOT, "logs", "eval", "test_controls_2", "testseed6"))
F.D["round3"] = F.load(os.path.join(F.ROOT, "logs", "eval", "test_controls_3", "testseed6"))
F.D["round4"] = F.load(os.path.join(F.ROOT, "logs", "eval", "test_controls_4", "testseed6"))
BOTH = "dualclip_lamsched"
SRC = defaultdict(lambda: "limiter")
SRC.update({"mlp_ppo_fs120": "round2", f"mlp_{BOTH}_fs120": "round2",
            "mlp_ppo_estpos": "round3", f"mlp_{BOTH}_estpos": "round3",
            "xlstm_ppo_floor05": "round3", "mamba_ppo_floor05": "round3", "gtrxl_ppo_floor05": "round2",
            "gru_ppo_estpos": "round4", f"gru_{BOTH}_estpos": "round4"})
SETS = [("12 m area, all (40)", F.STD + F.LONG), ("standard missions (14)", F.STD),
        ("long missions (26)", F.LONG), ("15 m area (6)", F.A15)]
REFS = {"MLP": ("mlp_ppo", f"mlp_{BOTH}"), "B (wide MLP)": ("mlpwide_ppo", f"mlpwide_{BOTH}"),
        "C (true position)": ("mlp_ppo_privpos", f"mlp_{BOTH}_privpos"),
        "D (frame-stacked)": ("mlp_ppo_fs120", f"mlp_{BOTH}_fs120"),
        "E (estimate)": ("mlp_ppo_estpos", f"mlp_{BOTH}_estpos")}
GE = ("gru_ppo_estpos", f"gru_{BOTH}_estpos")
C40 = F.STD + F.LONG


def fmt(v, lo, hi, d=3):
    return f"{v:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]{'*' if lo > 0 or hi < 0 else ''}"


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def welch(groups, weights, level=0.95):
    est = sum(w * g.mean() for g, w in zip(groups, weights))
    terms = [w * w * g.var(ddof=1) / len(g) for g, w in zip(groups, weights)]
    se = np.sqrt(sum(terms))
    df = sum(terms) ** 2 / sum(t * t / (len(g) - 1) for t, g in zip(terms, groups) if t > 0)
    q = stats.t.ppf(0.5 + level / 2, df)
    return est, est - q * se, est + q * se, 2 * stats.t.sf(abs(est) / se, df)


def R(cell, cs, m="success_rate", tf=None, seeds=(1, 2, 3, 4, 5)):
    d = F.D[SRC[cell]]
    x = np.array([np.mean([float(d[(cell, c)][s][m]) for c in cs]) for s in seeds])
    return tf(x) if tf else x


def mean_I(cs, ref, tf=None, drop=None):
    drop = drop or {}
    g, w = [], []
    for mem in F.MEMS:
        for cell, sign in ((f"{mem}_{BOTH}", 0.2), (f"{mem}_ppo", -0.2)):
            g.append(R(cell, cs, tf=tf, seeds=[s for s in range(1, 6) if s not in drop.get(cell, ())]))
            w.append(sign)
    return welch(g + [R(ref[1], cs, tf=tf), R(ref[0], cs, tf=tf)], w + [-1, 1])


def per_I(mem, cs, ref=REFS["MLP"], tf=None, drop=None, m="success_rate"):
    drop = drop or {}
    cells = [f"{mem}_{BOTH}", f"{mem}_ppo"]
    g = [R(c, cs, m, tf, seeds=[s for s in range(1, 6) if s not in drop.get(c, ())]) for c in cells]
    return welch(g + [R(ref[1], cs, m, tf), R(ref[0], cs, m, tf)], [1, -1, -1, 1])


L = []
say = L.append
say("# Further analyses of the logged results (scripts/uav_research/controls_numbers_5.py)\n")
say("Main protocol (altitude limit 4.9 m), test seed 6, 512 episodes per condition and policy. A run's score is its "
    "mean over the condition set; 5 seeds per cell; 95% Welch t intervals over seeds; `*` = interval excludes 0.\n")

# ---------------------------------------------------------------------------------------------------- T1
say("## T1 Mean interaction on the log-odds scale (logit of each run's success rate over the set)\n")
say("| reference | " + " | ".join(n for n, _ in SETS) + " |")
say("|---|" + "---|" * len(SETS))
for lab, ref in REFS.items():
    row = []
    for _, cs in SETS:
        e, lo, hi, p = mean_I(cs, ref, tf=logit)
        row.append(f"{fmt(e, lo, hi, 2)} (p = {p:.2g})")
    say(f"| {lab} | " + " | ".join(row) + " |")
row = []
for _, cs in SETS:
    e, lo, hi, p = welch([R(GE[1], cs, tf=logit), R(GE[0], cs, tf=logit),
                          R(REFS['E (estimate)'][1], cs, tf=logit), R(REFS['E (estimate)'][0], cs, tf=logit)],
                         [1, -1, -1, 1])
    row.append(f"{fmt(e, lo, hi, 2)} (p = {p:.2g})")
say("| GRU+E vs E | " + " | ".join(row) + " |")
say("\nSame contrasts on the success scale, for comparison:\n")
for lab, ref in REFS.items():
    say(f"- vs {lab}: " + "; ".join(f"{n} {fmt(*mean_I(cs, ref)[:3])}" for n, cs in SETS))

# ---------------------------------------------------------------------------------------------------- T2
say("\n## T2 GRU+E against E: 90% interval of the interaction (equivalence bound)\n")
E_ = REFS["E (estimate)"]
for n, cs in SETS[:3]:
    ge = welch([R(GE[1], cs), R(GE[0], cs), R(E_[1], cs), R(E_[0], cs)], [1, -1, -1, 1], level=0.90)
    gr = welch([R(f"gru_{BOTH}", cs), R("gru_ppo", cs), R(E_[1], cs), R(E_[0], cs)], [1, -1, -1, 1], level=0.95)
    say(f"- {n}: GRU+E vs E {fmt(*ge[:3])} (90%); GRU vs E {fmt(*gr[:3])} (95%)")

# ---------------------------------------------------------------------------------------------------- T3
say("\n## T3 KL-adaptive learning rate under the noise floor (median over seeds of the mean of the last 300 "
    "iterations)\n")
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator  # noqa: E402


def late_lr(exp):
    vals = []
    for d in sorted(glob.glob(os.path.join(F.LOGS, exp, "*_s[1-5]"))):
        lr = {}
        for ev in sorted(glob.glob(os.path.join(d, "events.out.tfevents.*"))):
            ea = EventAccumulator(ev, size_guidance={"scalars": 0})
            ea.Reload()
            if "Loss/learning_rate" in ea.Tags()["scalars"]:
                lr.update({x.step: x.value for x in ea.Scalars("Loss/learning_rate")})
        if max(lr, default=-1) >= 1499:
            vals.append(np.array([lr[k] for k in sorted(lr)])[-300:].mean())
    return np.median(vals), len(vals)


for n in F.MEMS:
    ppo, n0 = late_lr(f"sar_arena12_{n}_ppo")
    flo, n1 = late_lr(f"sar_arena12_{n}_ppo_floor05")
    dcl, n2 = late_lr(f"sar_arena12_{n}_{BOTH}")
    say(f"- {F.NAME[n]}: PPO {ppo:.2e} ({n0} runs), floor {flo:.2e} ({n1}), DC-λ {dcl:.2e} ({n2}); "
        f"floor/PPO {flo / ppo:.2f}, DC-λ/PPO {dcl / ppo:.2f}")

# ---------------------------------------------------------------------------------------------------- T4
say("\n## T4 Resumed grid runs\n")
say("A run was resumed when an earlier part of it is kept in logs/rsl_rl/_resumed_parts/. The iteration is the first "
    "iteration logged by each later part, which continued from the checkpoint of that iteration.\n")


def first_step(d):
    steps = []
    for ev in glob.glob(os.path.join(d, "events.out.tfevents.*")):
        ea = EventAccumulator(ev, size_guidance={"scalars": 0})
        ea.Reload()
        if "Loss/learning_rate" in ea.Tags()["scalars"]:
            steps += [x.step for x in ea.Scalars("Loss/learning_rate")]
    return min(steps) if steps else None


RES = {}
for exp_dir in sorted(glob.glob(os.path.join(F.LOGS, "_resumed_parts", "sar_arena12_*"))):
    exp = os.path.basename(exp_dir)
    net = exp[len("sar_arena12_"):].split("_")[0]
    ver = exp[len("sar_arena12_") + len(net) + 1:]
    parts = defaultdict(list)
    for part in glob.glob(os.path.join(exp_dir, "*")):
        parts[int(re.search(r"_s(\d)(?:_part\d+)?$", os.path.basename(part)).group(1))].append(part)
    for seed, ps in parts.items():
        final = glob.glob(os.path.join(F.LOGS, exp, f"*_s{seed}"))
        segs = sorted(ps, key=lambda d: (first_step(d) or 0, d)) + final
        RES[(net, ver, seed)] = [first_step(d) for d in segs[1:]]
say("| network | PPO version | seed | resumed from iteration(s) |")
say("|---|---|---|---|")
for (net, ver, s), its in sorted(RES.items()):
    say(f"| {F.NAME[net]} | {F.VNAME[ver]} | {s} | {', '.join(str(i) for i in its)} |")
say(f"\n{len(RES)} runs: " + ", ".join(f"{F.NAME[k]} {sum(1 for r in RES if r[0] == k)}" for k in F.MEMS
                                       if any(r[0] == k for r in RES)))
drop = defaultdict(set)
for net, ver, s in RES:
    drop[f"{net}_{ver}"].add(s)
say("\nPPO and DC-λ runs left out of the interaction: "
    + ", ".join(f"{c} s{sorted(v)}" for c, v in sorted(drop.items()) if c.endswith(("_ppo", BOTH))))
for n, cs in SETS[:3]:
    say(f"- {n}: mean I all runs {fmt(*mean_I(cs, REFS['MLP'])[:3])}, without resumed runs "
        f"{fmt(*mean_I(cs, REFS['MLP'], drop=drop)[:3])}")
    say("  - per network without resumed runs: " + "; ".join(
        f"{F.NAME[m]} {fmt(*per_I(m, cs, drop=drop)[:3], d=2)} (all runs {fmt(*per_I(m, cs)[:3], d=2)})"
        for m in ("lstm", "gtrxl", "xlstm")))

# ---------------------------------------------------------------------------------------------------- T5
say("\n## T5 Conditions with drifting odometry only\n")
odo = [c for c in C40 if "position_fix_interval=1 " in F.D["limiter"][("gru_ppo", c)][1]["env_overrides"] + " "]
for c in odo + [odo]:
    cs = c if isinstance(c, list) else [c]
    mlp = (R("mlp_ppo", cs).mean(), R(f"mlp_{BOTH}", cs).mean())
    mem = (np.mean([R(f"{m}_ppo", cs).mean() for m in F.MEMS]), np.mean([R(f"{m}_{BOTH}", cs).mean() for m in F.MEMS]))
    say(f"- {'all three' if isinstance(c, list) else c}: MLP {mlp[0]:.3f} -> {mlp[1]:.3f}, memory {mem[0]:.3f} -> "
        f"{mem[1]:.3f}, mean I {fmt(*mean_I(cs, REFS['MLP'])[:3])}, vs E {fmt(*mean_I(cs, REFS['E (estimate)'])[:3])}")

# ---------------------------------------------------------------------------------------------------- T6
say("\n## T6 Failures per second of flight (12 m area, 40 conditions)\n")
say("Per run: (sum over conditions of the failure rate) / (sum over conditions of the mean episode length), i.e. "
    "failures per second of flight, since every condition has 512 episodes. Values are per 100 s of flight.\n")


def haz(cell, m, seeds=(1, 2, 3, 4, 5)):
    d = F.D[SRC[cell]]
    return np.array([100 * sum(float(d[(cell, c)][s][m]) for c in C40)
                     / sum(float(d[(cell, c)][s]["episode_length_s"]) for c in C40) for s in seeds])


for m, lab in (("out_of_bounds_rate", "out of area"), ("collision_rate", "collision")):
    say(f"\n### {lab}\n")
    say("| network | PPO | DC-λ | DC-λ − PPO |")
    say("|---|---|---|---|")
    for n in F.NETS:
        a, b = haz(f"{n}_ppo", m), haz(f"{n}_{BOTH}", m)
        say(f"| {F.NAME[n]} | {a.mean():.3f} | {b.mean():.3f} | {fmt(*welch([b, a], [1, -1])[:3])} |")
    for lab2, ref in (("MLP", REFS["MLP"]), ("E", REFS["E (estimate)"])):
        g, w = [], []
        for mem in F.MEMS:
            g += [haz(f"{mem}_{BOTH}", m), haz(f"{mem}_ppo", m)]
            w += [0.2, -0.2]
        say(f"- mean interaction vs {lab2}: {fmt(*welch(g + [haz(ref[1], m), haz(ref[0], m)], w + [-1, 1])[:3])}")
    ln = {n: (np.mean([float(F.D['limiter'][(f'{n}_ppo', c)][s]['episode_length_s']) for c in C40 for s in range(1, 6)]),
              np.mean([float(F.D['limiter'][(f'{n}_{BOTH}', c)][s]['episode_length_s']) for c in C40 for s in range(1, 6)]))
          for n in F.NETS}
say("\nMean episode length (s), PPO / DC-λ: " + "; ".join(f"{F.NAME[n]} {a:.1f} / {b:.1f}" for n, (a, b) in ln.items()))

# ---------------------------------------------------------------------------------------------------- T7
say("\n## T7 Training diagnostics of the grid (TensorBoard, earlier parts of resumed runs merged by iteration)\n")
say("ratio_max is the largest probability ratio of an update (over all its mini-batches), dual_clip_frac the share of "
    "samples on which the dual-clip bound was active. Both: median over seeds of the per-run mean over the first / "
    "last 300 iterations. Noise: Policy/mean_noise_std, mean of the last 50 iterations per run, median [min, max] "
    "over seeds.\n")
TAGS7 = ("Mechanism/ratio_max", "Mechanism/dual_clip_frac", "Policy/mean_noise_std")


def tb_merged(exp, tags=TAGS7):
    """Per-seed arrays of TAGS7 over iterations 0-1499; an earlier part of a resumed run (logs/rsl_rl/_resumed_parts/,
    folders ending in _s<seed> or named <net>_<version>_s<seed>_part<k>) is read first and later values win."""
    out = defaultdict(list)
    for d in sorted(glob.glob(os.path.join(F.LOGS, exp, "*_s[1-5]"))):
        seed = d.rsplit("_s", 1)[1]
        parts = sorted(glob.glob(os.path.join(F.LOGS, "_resumed_parts", exp, f"*_s{seed}*")))
        byt = defaultdict(dict)
        for p_ in parts + [d]:
            for ev in sorted(glob.glob(os.path.join(p_, "events.out.tfevents.*"))):
                ea = EventAccumulator(ev, size_guidance={"scalars": 0})
                ea.Reload()
                for tag in tags:
                    if tag in ea.Tags()["scalars"]:
                        byt[tag].update({x.step: x.value for x in ea.Scalars(tag)})
        for tag, v in byt.items():
            if sorted(v)[:1500] != list(range(1500)):
                raise SystemExit(f"{exp} seed {seed}: {tag} does not cover iterations 0-1499")
            out[tag].append(np.array([v[k] for k in range(1500)]))
    return out


VNAME = {"ppo": "PPO", "dualclip": "dual-clip alone", "lamsched": "GAE-λ schedule alone", BOTH: "DC-λ"}
for n in F.NETS:
    row_d, row_n = [], []
    for v in F.ALLV:
        tb = tb_merged(f"sar_arena12_{n}_{v}")
        nz = [r[-50:].mean() for r in tb["Policy/mean_noise_std"]]
        row_n.append(f"{VNAME[v]} {np.median(nz):.2f} [{min(nz):.2f}, {max(nz):.2f}]")
        if v in ("ppo", BOTH):
            med = lambda tag, sl: np.median([r[sl].mean() for r in tb[tag]])  # noqa: E731
            row_d.append(f"{VNAME[v]} ({len(nz)} runs) ratio_max {med('Mechanism/ratio_max', slice(0, 300)):.1f} / "
                         f"{med('Mechanism/ratio_max', slice(-300, None)):.1f}, dual_clip_frac "
                         f"{100 * med('Mechanism/dual_clip_frac', slice(0, 300)):.2f}% / "
                         f"{100 * med('Mechanism/dual_clip_frac', slice(-300, None)):.2f}%")
    say(f"- {F.NAME[n]}: " + "; ".join(row_d))
    say(f"  - final noise: " + "; ".join(row_n))

# ---------------------------------------------------------------------------------------------------- T8
say("\n## T8 Model sizes and the early learning rate under DC-λ\n")


def logged_params(exp):
    """(actor + critic, actor) trainable parameters as logged by the runner (Model/num_params_*), checked equal over
    the five seeds."""
    vals = set()
    for d in sorted(glob.glob(os.path.join(F.LOGS, exp, "*_s[1-5]"))):
        got = {}
        for ev in sorted(glob.glob(os.path.join(d, "events.out.tfevents.*"))):
            ea = EventAccumulator(ev, size_guidance={"scalars": 0})
            ea.Reload()
            for tag in ("Model/num_params_actor_critic", "Model/num_params_actor"):
                if tag in ea.Tags()["scalars"] and tag not in got:
                    got[tag] = int(ea.Scalars(tag)[0].value)
        vals.add((got["Model/num_params_actor_critic"], got["Model/num_params_actor"]))
    if len(vals) != 1:
        raise SystemExit(f"{exp}: parameter counts differ over seeds: {vals}")
    return vals.pop()


def policy_cfg(exp):
    """Scalar settings of the policy block of params/agent.yaml (seed 1), read without a YAML package."""
    d = sorted(glob.glob(os.path.join(F.LOGS, exp, "*_s1")))[0]
    cfg, inside = {}, False
    for line in open(os.path.join(d, "params", "agent.yaml")):
        if re.match(r"^policy:", line):
            inside = True
        elif inside and re.match(r"^\S", line):
            break
        elif inside:
            m = re.match(r"^  (\w+): (\S+)$", line.rstrip())
            if m:
                cfg[m.group(1)] = m.group(2)
    return cfg


def state_values(n, c):
    """Values of the memory state of one core, as built in
    scripts/reinforcement_learning/rsl_rl/policies/memory_cores.py (init_state of each core)."""
    if n in ("gru", "lstm"):
        h = int(c["core_hidden_dim"])
        return h if n == "gru" else 2 * h  # GRU h, LSTM (h, c)
    if n == "gtrxl":
        return int(c["core_memory_len"]) * int(c["core_dim"])  # window of the last M layer inputs
    if n == "mamba":
        inner = int(c["core_dim"]) * int(c.get("core_expand", 2))
        return inner * (int(c.get("core_d_state", 16)) + int(c.get("core_d_conv", 4)) - 1)  # SSM state + conv state
    if n == "xlstm":
        d, nh = int(c["core_dim"]), int(c.get("core_heads", 4))
        E = int(np.ceil(2 * d / 64) * 64)  # mLSTM inner width: proj_factor 2, rounded up to a multiple of 64
        dh = E // nh
        return nh * dh * dh + nh * dh + nh + 3 * E + 4 * d + 3 * d  # mLSTM C, n, m, conv; sLSTM y, c, n, m, conv
    raise ValueError(n)


P = {n: logged_params(f"sar_arena12_{n}_ppo") for n in F.NETS}
for v in (BOTH,):
    for n in F.NETS:
        if logged_params(f"sar_arena12_{n}_{v}") != P[n]:
            raise SystemExit(f"{n}: parameter count differs between PPO and DC-λ")
say("Parameters (actor + critic / actor): " + "; ".join(f"{F.NAME[n]} {P[n][0]:,} / {P[n][1]:,}" for n in F.NETS))
for lab, exp in (("B (wide MLP)", "sar_arena12_mlpwide_ppo"), ("C (true position)", "sar_arena12privpos_mlp_ppo"),
                 ("D (frame-stacked)", "sar_arena12fs120_mlp_ppo"), ("E (estimate)", "sar_arena12estpos_mlp_ppo"),
                 ("GRU+E", "sar_arena12estpos_gru_ppo")):
    ac, a = logged_params(exp)
    say(f"- {lab}: {ac:,} / {a:,}")
core = {n: P[n][1] - P["mlp"][1] for n in F.MEMS}  # actor of a memory network = actor of the MLP + one core
say("Weights of each memory core (actor of the network minus actor of the MLP; the critic has its own core of the "
    "same size): " + "; ".join(f"{F.NAME[n]} {core[n]:,}" for n in F.MEMS)
    + f"; range {min(core.values()):,} to {max(core.values()):,}")
say("Memory state of one core (values): "
    + "; ".join(f"{F.NAME[n]} {state_values(n, policy_cfg(f'sar_arena12_{n}_ppo')):,}" for n in F.MEMS))
say("\nEarly KL-adaptive learning rate (median over seeds of the mean over iterations 1-300, earlier parts of resumed "
    "runs merged), PPO / DC-λ and their ratio:")
for n in F.MEMS:
    e = [np.median([r[:300].mean() for r in tb_merged(f"sar_arena12_{n}_{v}", ("Loss/learning_rate",))
                    ["Loss/learning_rate"]]) for v in ("ppo", BOTH)]
    say(f"- {F.NAME[n]}: {e[0]:.2e} / {e[1]:.2e}, PPO / DC-λ {e[0] / e[1]:.2f}")

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
open(args.out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
