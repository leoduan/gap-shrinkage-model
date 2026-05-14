#!/usr/bin/env python
"""
ACF boxplots over 40 lags for all p=500 theta coefficients,
pooled across all reps, for gap-shrink α=1000 and bayes-lasso.
Run with:  mamba run -n leo python plot_exp1_acf.py
"""

from jax import config
config.update("jax_enable_x64", True)

import glob, os
import numpy as np
import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIMS_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS   = os.path.join(SIMS_DIR, "results", "exp1")
PLOTS_DIR = os.path.join(SIMS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

N_LAGS   = 40
TARGET_N = 200
TARGET_P = 500

METHODS = [
    ("gap-shrink", "1000", "Gap Shrinkage", "#2196F3", "exp1_acf_gap_shrink.pdf"),
    ("bayes-lasso", "na",  "Bayes lasso",   "#9C27B0", "exp1_acf_bayes_lasso.pdf"),
]


def acf_matrix(chains, n_lags):
    """
    Compute ACF for each column of chains (shape S x p) up to n_lags.
    Returns array of shape (n_lags, p).
    """
    S, p = chains.shape
    result = np.empty((n_lags, p))
    chains_centered = chains - chains.mean(axis=0)
    var = (chains_centered ** 2).mean(axis=0)
    var = np.where(var == 0, 1.0, var)
    for lag in range(1, n_lags + 1):
        cov = (chains_centered[:S - lag] * chains_centered[lag:]).mean(axis=0)
        result[lag - 1] = cov / var
    return result


def get_theta_samples(post, method):
    if method == "gap-shrink":
        return np.array(post["theta"]).reshape(-1, TARGET_P)
    else:
        return np.array(post["theta"]).reshape(-1, TARGET_P)


def load_acfs(method, alpha):
    """Load all reps and return ACF array of shape (n_lags, n_reps * p)."""
    pat = os.path.join(RESULTS, f"rep*_n{TARGET_N}_p{TARGET_P}_method{method}_alpha{alpha}.nc")
    all_acfs = []
    for fpath in sorted(glob.glob(pat)):
        try:
            idata = az.from_netcdf(fpath)
            samps = get_theta_samples(idata.posterior, method)  # (S, p)
            acfs  = acf_matrix(samps, N_LAGS)                   # (n_lags, p)
            all_acfs.append(acfs)
            print(f"  loaded {os.path.basename(fpath)}")
        except Exception as e:
            print(f"  skipped {os.path.basename(fpath)}: {e}")
    if not all_acfs:
        return None
    return np.concatenate(all_acfs, axis=1)  # (n_lags, n_reps * p)


def plot_acf(method, alpha, label, color, fname):
    print(f"\nLoading {label}...")
    acfs = load_acfs(method, alpha)
    if acfs is None:
        print("  no data"); return

    lags = np.arange(0, N_LAGS + 1)
    lag0 = np.ones(acfs.shape[1])  # ACF at lag 0 is always 1
    fig, ax = plt.subplots(figsize=(16, 6))

    bp = ax.boxplot(
        [lag0] + [acfs[lag - 1] for lag in lags[1:]],
        positions=lags,
        patch_artist=True,
        widths=0.6,
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(linewidth=1.0),
        capprops=dict(linewidth=1.0),
        flierprops=dict(marker=".", markersize=1, alpha=0.2),
        showfliers=False,
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Lag", fontsize=28)
    ax.set_ylabel("ACF", fontsize=28)
    ax.tick_params(labelsize=24)
    ax.set_xticks(lags[::5])
    ax.set_xlim(-0.5, N_LAGS + 0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, fname)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    print(f"saved {out}")
    plt.close(fig)


for method, alpha, label, color, fname in METHODS:
    plot_acf(method, alpha, label, color, fname)
