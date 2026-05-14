#!/usr/bin/env python
"""
Traceplot of sigma for selected methods, rep 0.
Run with:  mamba run -n leo python plot_exp1_trace.py
"""

from jax import config
config.update("jax_enable_x64", True)

import os
import numpy as np
import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIMS_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS   = os.path.join(SIMS_DIR, "results", "exp1")
PLOTS_DIR = os.path.join(SIMS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

TARGET_REP = 0
TARGET_N   = 200
TARGET_P   = 500

METHODS = [
    ("gap-shrink",   "1000", "Gap Shrinkage",                      "#2196F3"),
    ("gdp",          "na",   "Gen. Double Pareto\n(Laplace cond.)", "#795548"),
    ("gdp-marginal", "na",   "Gen. Double Pareto\n(Marginal)",      "#FF5722"),
    ("l1ball",       "na",   "L1-ball projected",                   "#4CAF50"),
    ("bayes-lasso",  "na",   "Bayes lasso",                         "#9C27B0"),
]


def get_sigma(post, method):
    """Return sigma chain (1D array)."""
    return np.array(post["sigma"]).ravel()


fig, axes = plt.subplots(1, len(METHODS), figsize=(5 * len(METHODS), 4), sharey=False)

for ax, (method, alpha, label, color) in zip(axes, METHODS):
    fname = f"rep{TARGET_REP:03d}_n{TARGET_N}_p{TARGET_P}_method{method}_alpha{alpha}.nc"
    fpath = os.path.join(RESULTS, fname)
    try:
        idata = az.from_netcdf(fpath)
        sigma = get_sigma(idata.posterior, method)
        ax.plot(sigma, color=color, linewidth=0.5, alpha=0.9)
    except Exception as e:
        ax.text(0.5, 0.5, f"no data", transform=ax.transAxes, ha="center")

    ax.set_title(label, fontsize=20, fontweight="bold")
    ax.set_xlabel("Iteration", fontsize=20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=18)
    ax.tick_params(axis="y", labelleft=False)

# draw 3 dashed lines at 25/50/75% of each panel's y range, ticks at 0/25/50/75/100%
for ax in axes:
    ylo, yhi = ax.get_ylim()
    positions = [ylo + f * (yhi - ylo) for f in (0.0, 0.25, 0.50, 0.75, 1.0)]
    for p in positions[1:-1]:
        ax.axhline(p, color="gray", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_yticks(positions)
    ax.set_ylim(ylo, yhi)

axes[0].set_ylabel("", fontsize=24)
fig.tight_layout(pad=0.5, w_pad=0.8)

out = os.path.join(PLOTS_DIR, "exp1_trace_sigma.pdf")
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"saved {out}")
plt.close(fig)
