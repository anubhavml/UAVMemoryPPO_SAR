"""Selects the 5 tiered 12 m test conditions that are re-run in a new 15 m arena (rule fixed before any
results of the 1500-iteration grid existed).

For each of the 40 conditions t_* (test seed 6, 512 layouts; mean over the 5 training seeds per cell):
  score       interaction = mean over the 5 memory networks of [success(dualclip_lamsched) - success(ppo)]
                            - [MLP success(dualclip_lamsched) - MLP success(ppo)]
  filter (a)  not a floor: the best cell (any network, any PPO version) reaches success >= 0.30
  filter (b)  the method wins: mean success of the 5 memory networks with dualclip_lamsched > the best MLP version
              (max over MLP ppo / dualclip / lamsched / dualclip_lamsched)
  selection   the 5 conditions with the highest interaction that pass both filters (fewer if fewer pass; the rule is
              not loosened afterwards)
The same 5 conditions are then run for every trained model (one 15 m exam for all).

    python scripts/uav_research/select_arena15_conditions.py <eval folder with testseed6/t_*/*.csv>
"""

import csv
import glob
import os
import statistics as st
import sys
from collections import defaultdict

MEMORY = ["lstm", "gru", "gtrxl", "xlstm", "mamba"]
MLP_VERSIONS = ["ppo", "dualclip", "lamsched", "dualclip_lamsched"]


def load(folder):
    res = defaultdict(lambda: defaultdict(list))  # condition -> (l2, l1) -> [success per seed]
    for f in glob.glob(os.path.join(folder, "testseed6", "t_*", "*.csv")):
        for r in csv.DictReader(open(f)):
            res[r["condition"]][(r["l2"], r["l1"])].append(float(r["success_rate"]))
    return res


def main(folder, k=5, floor=0.30):
    res = load(folder)
    rows = []
    for cond, cells in sorted(res.items()):
        m = {key: st.mean(v) for key, v in cells.items()}
        need = [(n, l) for n in MEMORY for l in ("ppo", "dualclip_lamsched")] + [("mlp", l) for l in MLP_VERSIONS]
        missing = [key for key in need if key not in m]
        if missing:
            print(f"{cond}: missing cells {missing}; skipped")
            continue
        mem_gain = st.mean(m[(n, "dualclip_lamsched")] - m[(n, "ppo")] for n in MEMORY)
        mlp_gain = m[("mlp", "dualclip_lamsched")] - m[("mlp", "ppo")]
        interaction = mem_gain - mlp_gain
        best_cell = max(m.values())
        mem_method = st.mean(m[(n, "dualclip_lamsched")] for n in MEMORY)
        best_mlp = max(m[("mlp", l)] for l in MLP_VERSIONS)
        ok = best_cell >= floor and mem_method > best_mlp
        rows.append((cond, interaction, best_cell, mem_method, best_mlp, ok))
    rows.sort(key=lambda r: -r[1])
    print(f"{'condition':10s} {'interaction':>11s} {'best cell':>9s} {'memory+method':>13s} {'best MLP':>8s}  pass")
    for r in rows:
        print(f"{r[0]:10s} {r[1]:+11.3f} {r[2]:9.2f} {r[3]:13.2f} {r[4]:8.2f}  {'yes' if r[5] else 'no'}")
    chosen = [r[0] for r in rows if r[5]][:k]
    print(f"\nselected for the 15 m arena ({len(chosen)} of {k}): {' '.join(chosen)}")
    return chosen


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "logs/eval/test_without_limit")
