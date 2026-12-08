"""Paper figure: flight paths of the MLP and one memory network (--mem, default LSTM)
under PPO and DC-λ on one recorded test layout.

Reads the record_episodes.py output of one condition (raw/<net>_<version>.npz, each the seed closest to its cell
median) and draws one top-down panel per policy with plot_episodes.panel (path coloured by time, victims green =
confirmed / red = missed, orange dots = detections near a victim, grey x = other detections).

    python scripts/uav_research/make_flight_paths_figure.py \
        --raw logs/analysis/episodes_videos/t_mod06/raw --layout 0 \
        --out logs/analysis/paper_figures
"""

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_episodes as pe  # noqa: E402

NAMES = {"gru": "GRU", "lstm": "LSTM", "gtrxl": "GTrXL", "xlstm": "xLSTM", "mamba": "Mamba"}

ap = argparse.ArgumentParser()
ap.add_argument("--raw", required=True)
ap.add_argument("--layout", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--name", default="fig_flight_paths")
ap.add_argument("--mem", default="lstm", choices=sorted(NAMES), help="memory network shown next to the MLP")
args = ap.parse_args()
M = NAMES[args.mem]
AGENTS = [("mlp_ppo", "MLP, PPO"), ("mlp_both", "MLP, DC-λ"), (f"{args.mem}_ppo", f"{M}, PPO"),
          (f"{args.mem}_both", f"{M}, DC-λ")]

data = {k: np.load(os.path.join(args.raw, f"{k}.npz"), allow_pickle=True) for k, _ in AGENTS}
pe.TITLE.update(dict(AGENTS))
fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.35))
lc = None
for ax, (k, _) in zip(axes, AGENTS):
    lc = pe.panel(ax, data[k], k, args.layout)
t_max = max(pe.ep_len(data[k], args.layout) for k, _ in AGENTS) * float(data[AGENTS[0][0]]["step_dt"])
for ax in axes:  # one shared time scale so colours are comparable across panels
    for c in ax.collections:
        if hasattr(c, "set_clim") and c.get_array() is not None and c.get_array().ndim == 1 and len(c.get_array()) > 50:
            c.set_clim(0, t_max)
cb = fig.colorbar(lc, ax=axes, fraction=0.012, pad=0.01)
cb.set_label("time (s)", fontsize=7)
cb.ax.tick_params(labelsize=6)
os.makedirs(args.out, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(args.out, f"{args.name}.{ext}"), dpi=300 if ext == "png" else None, bbox_inches="tight",
                metadata={"CreationDate": None} if ext == "pdf" else {"Software": None})
print("condition", str(data[AGENTS[-1][0]]["condition"]), "layout", args.layout,
      {k: str(data[k]["end"][args.layout]) for k, _ in AGENTS})
