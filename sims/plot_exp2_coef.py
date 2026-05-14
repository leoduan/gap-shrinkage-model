#!/usr/bin/env python
"""
Plot ground-truth vs posterior violin plots for exp2 (group sparsity).
All p=60 coefficients, one file per method, representative replicate (rep 0).
Run with:  mamba run -n leo python plot_exp2_coef.py
"""

from jax import config
config.update("jax_enable_x64", True)

import glob, os
import numpy as np
import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIMS_DIR   = os.path.dirname(os.path.abspath(__file__))
RESULTS    = os.path.join(SIMS_DIR, "results", "exp2")
PLOTS_DIR  = os.path.join(SIMS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

N_GROUPS  = 3
GROUP_SZ  = 20
P         = N_GROUPS * GROUP_SZ
TARGET_N  = 300
TARGET_REP = 0

METHODS = [
    ("gap-shrink-group", "1000", "Gap Shrinkage (α=1000)", "#2196F3", "exp2_coef_gap_shrink.pdf"),
    ("exact-group-proj", "na",   "Exact Group Proj.",      "#4CAF50", "exp2_coef_exact_proj.pdf"),
    ("group-horseshoe",  "na",   "Group Horseshoe",        "#FF9800", "exp2_coef_horseshoe.pdf"),
    ("group-lasso-bayes","na",   "Group LASSO",            "#9C27B0", "exp2_coef_group_lasso.pdf"),
]


def get_theta_samples(post, method):
    """Return posterior samples of theta, shape (S, p)."""
    if method == "gap-shrink-group":
        beta = np.array(post["beta"]).reshape(-1, P)
        lam  = np.array(post["lam"]).ravel()[:, None]   # (S, 1)
        u_parts = []
        for j in range(N_GROUPS):
            u_raw_j = np.array(post[f"u_raw_{j}"]).reshape(-1, GROUP_SZ)
            norms   = np.linalg.norm(u_raw_j, axis=1, keepdims=True) + 1e-10
            u_j     = lam * np.tanh(norms) / norms * u_raw_j
            u_parts.append(u_j)
        return beta - np.concatenate(u_parts, axis=1)
    elif method == "exact-group-proj":
        beta = np.array(post["beta"]).reshape(-1, P)
        lam  = np.array(post["lam"]).ravel()
        theta_parts = []
        for j in range(N_GROUPS):
            beta_j = beta[:, j * GROUP_SZ:(j + 1) * GROUP_SZ]
            norms  = np.linalg.norm(beta_j, axis=1, keepdims=True) + 1e-10
            theta_parts.append(np.maximum(1.0 - lam[:, None] / norms, 0.0) * beta_j)
        return np.concatenate(theta_parts, axis=1)
    else:
        # group-horseshoe and group-lasso-bayes store theta_0, theta_1, theta_2
        parts = []
        for j in range(N_GROUPS):
            parts.append(np.array(post[f"theta_{j}"]).reshape(-1, GROUP_SZ))
        return np.concatenate(parts, axis=1)


# ── load reference replicate ──────────────────────────────────────────────────
pat = os.path.join(RESULTS, f"rep{TARGET_REP:03d}_n{TARGET_N}_*.nc")
theta0 = active_group = None

for fpath in sorted(glob.glob(pat)):
    try:
        idata = az.from_netcdf(fpath)
        attrs = dict(idata.attrs)
        if "theta0" in attrs:
            theta0       = np.array(attrs["theta0"])
            active_group = int(attrs.get("active_group", -1))
            break
    except Exception:
        continue

if theta0 is None:
    raise RuntimeError(f"Could not find theta0 for rep {TARGET_REP}")

coords = np.arange(1, P + 1)


def plot_one(method, alpha, label, color, fname):
    samps = None
    for fpath in sorted(glob.glob(pat)):
        try:
            idata = az.from_netcdf(fpath)
        except Exception:
            continue
        attrs = dict(idata.attrs)
        if attrs.get("method") == method and str(attrs.get("alpha", "na")) == alpha:
            samps = get_theta_samples(idata.posterior, method)
            break

    fig, ax = plt.subplots(figsize=(14, 5))

    if samps is None:
        ax.set_title(f"{label}  (no data)", fontsize=11)
    else:
        vp = ax.violinplot(
            [samps[:, j] for j in range(P)],
            positions=coords,
            widths=0.7,
            showmedians=True,
            showextrema=False,
        )
        for body in vp["bodies"]:
            body.set_facecolor(color)
            body.set_alpha(0.55)
        vp["cmedians"].set_color("black")
        vp["cmedians"].set_linewidth(1.5)

        ax.scatter(coords, theta0, color="crimson", zorder=5,
                   s=120, marker="*", label="true θ₀")
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")

        # shade active group
        if active_group >= 0:
            g_start = active_group * GROUP_SZ + 1
            g_end   = g_start + GROUP_SZ - 1
            ax.axvspan(g_start - 0.5, g_end + 0.5, color="gold", alpha=0.15,
                       zorder=0, label=f"active group {active_group}")

        # draw group dividers
        for g in range(1, N_GROUPS):
            ax.axvline(g * GROUP_SZ + 0.5, color="gray", linewidth=0.8,
                       linestyle=":", alpha=0.7)

    ax.set_ylabel("θ", fontsize=26)
    ax.set_xticks([g * GROUP_SZ + GROUP_SZ // 2 for g in range(N_GROUPS)])
    ax.set_xticklabels([f"Group {g}" for g in range(N_GROUPS)], fontsize=22)
    ax.tick_params(axis="y", labelsize=20)
    ax.legend(fontsize=20, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, fname)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    print(f"saved {out}")
    plt.close(fig)


for method, alpha, label, color, fname in METHODS:
    plot_one(method, alpha, label, color, fname)
