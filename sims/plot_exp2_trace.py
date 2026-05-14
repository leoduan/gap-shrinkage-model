#!/usr/bin/env python
"""
Traceplot of sigma for all four methods, rep 0, exp2 (group sparsity).
Run with:  mamba run -n leo python plot_exp2_trace.py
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
RESULTS   = os.path.join(SIMS_DIR, "results", "exp2")
PLOTS_DIR = os.path.join(SIMS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

TARGET_REP = 0
TARGET_N   = 300

METHODS = [
    ("gap-shrink-group",  "1000", "Gap Shrinkage",       "#2196F3"),
    ("exact-group-proj",  "na",   "Exact Group Proj.",   "#4CAF50"),
    ("group-horseshoe",   "na",   "Group Horseshoe",     "#FF9800"),
    ("group-lasso-bayes", "na",   "Group LASSO",         "#9C27B0"),
]


def get_sigma(post, method):
    if "sigma" in post:
        return np.array(post["sigma"]).ravel()
    return np.sqrt(np.array(post["sigma2"]).ravel())


fig, axes = plt.subplots(1, len(METHODS), figsize=(5 * len(METHODS), 4), sharey=False)

for ax, (method, alpha, label, color) in zip(axes, METHODS):
    fname = f"rep{TARGET_REP:03d}_n{TARGET_N}_method{method}_alpha{alpha}.nc"
    fpath = os.path.join(RESULTS, fname)
    try:
        idata = az.from_netcdf(fpath)
        sigma = get_sigma(idata.posterior, method)
        ax.plot(sigma, color=color, linewidth=0.5, alpha=0.9)
    except Exception:
        ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center")

    ax.set_title(label, fontsize=20, fontweight="bold")
    ax.set_xlabel("Iteration", fontsize=20)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=18)
    ax.tick_params(axis="y", labelleft=False)

for ax in axes:
    ylo, yhi = ax.get_ylim()
    positions = [ylo + f * (yhi - ylo) for f in (0.0, 0.25, 0.50, 0.75, 1.0)]
    for p in positions[1:-1]:
        ax.axhline(p, color="gray", linewidth=0.8, linestyle="--", alpha=0.6)
    ax.set_yticks(positions)
    ax.set_ylim(ylo, yhi)

axes[0].set_ylabel("σ", fontsize=24)
fig.tight_layout(pad=0.5, w_pad=0.8)

out = os.path.join(PLOTS_DIR, "exp2_trace_sigma.pdf")
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"saved {out}")
plt.close(fig)
