#!/usr/bin/env python
"""
ACF boxplots over 40 lags for all p=60 theta coefficients,
pooled across all 20 reps, for each method in exp2 (group sparsity).
Run with:  mamba run -n leo python plot_exp2_acf.py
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
RESULTS   = os.path.join(SIMS_DIR, "results", "exp2")
PLOTS_DIR = os.path.join(SIMS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

N_GROUPS = 3
GROUP_SZ = 20
P        = N_GROUPS * GROUP_SZ
N_LAGS   = 40
TARGET_N = 300

METHODS = [
    ("gap-shrink-group",  "1000", "Gap Shrinkage",       "#2196F3", "exp2_acf_gap_shrink.pdf"),
    ("exact-group-proj",  "na",   "Exact Group Proj.",   "#4CAF50", "exp2_acf_exact_proj.pdf"),
    ("group-horseshoe",   "na",   "Group Horseshoe",     "#FF9800", "exp2_acf_horseshoe.pdf"),
    ("group-lasso-bayes", "na",   "Group LASSO",         "#9C27B0", "exp2_acf_group_lasso.pdf"),
]


def acf_matrix(chains, n_lags):
    """Compute ACF for each column of chains (S x p) up to n_lags. Returns (n_lags, p)."""
    S, p = chains.shape
    result = np.empty((n_lags, p))
    c = chains - chains.mean(axis=0)
    var = np.where((c ** 2).mean(axis=0) == 0, 1.0, (c ** 2).mean(axis=0))
    for lag in range(1, n_lags + 1):
        result[lag - 1] = (c[:S - lag] * c[lag:]).mean(axis=0) / var
    return result


def get_theta_samples(post, method):
    if method == "gap-shrink-group":
        beta = np.array(post["beta"]).reshape(-1, P)
        lam  = np.array(post["lam"]).ravel()[:, None]
        u_parts = []
        for j in range(N_GROUPS):
            ur    = np.array(post[f"u_raw_{j}"]).reshape(-1, GROUP_SZ)
            norms = np.linalg.norm(ur, axis=1, keepdims=True) + 1e-10
            u_parts.append(lam * np.tanh(norms) / norms * ur)
        return beta - np.concatenate(u_parts, axis=1)
    elif method == "exact-group-proj":
        beta = np.array(post["beta"]).reshape(-1, P)
        lam  = np.array(post["lam"]).ravel()
        parts = []
        for j in range(N_GROUPS):
            bj    = beta[:, j * GROUP_SZ:(j + 1) * GROUP_SZ]
            norms = np.linalg.norm(bj, axis=1, keepdims=True) + 1e-10
            parts.append(np.maximum(1.0 - lam[:, None] / norms, 0.0) * bj)
        return np.concatenate(parts, axis=1)
    else:
        parts = [np.array(post[f"theta_{j}"]).reshape(-1, GROUP_SZ)
                 for j in range(N_GROUPS)]
        return np.concatenate(parts, axis=1)


def load_acfs(method, alpha):
    pat = os.path.join(RESULTS, f"rep*_n{TARGET_N}_method{method}_alpha{alpha}.nc")
    all_acfs = []
    for fpath in sorted(glob.glob(pat)):
        try:
            idata = az.from_netcdf(fpath)
            samps = get_theta_samples(idata.posterior, method)
            all_acfs.append(acf_matrix(samps, N_LAGS))
            print(f"  loaded {os.path.basename(fpath)}")
        except Exception as e:
            print(f"  skipped {os.path.basename(fpath)}: {e}")
    if not all_acfs:
        return None
    return np.concatenate(all_acfs, axis=1)   # (n_lags, n_reps * p)


def plot_acf(method, alpha, label, color, fname):
    print(f"\nLoading {label}...")
    acfs = load_acfs(method, alpha)
    if acfs is None:
        print("  no data"); return

    lags = np.arange(0, N_LAGS + 1)
    lag0 = np.ones(acfs.shape[1])
    fig, ax = plt.subplots(figsize=(16, 6))

    bp = ax.boxplot(
        [lag0] + [acfs[lag - 1] for lag in lags[1:]],
        positions=lags,
        patch_artist=True,
        widths=0.6,
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(linewidth=1.0),
        capprops=dict(linewidth=1.0),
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
