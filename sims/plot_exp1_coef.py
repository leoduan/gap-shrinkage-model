#!/usr/bin/env python
"""
Plot ground-truth vs posterior boxplots for exp1, n=200, p=500, first 15 coefficients.
One file per method.
Run with:  mamba run -n leo python plot_exp1_coef.py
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

N_SHOW     = 15
TARGET_N   = 200
TARGET_P   = 500
TARGET_REP = 0

METHODS = [
    ("gap-shrink", "1000", "gap-shrink α=1000", "#2196F3", "exp1_coef_gap_shrink.pdf"),
    ("bayes-lasso", "na",  "bayes-lasso",        "#9C27B0", "exp1_coef_bayes_lasso.pdf"),
]


def project_l1ball_np(v, radius):
    abs_v = np.abs(v)
    out = np.empty_like(v)
    for i, (row, r) in enumerate(zip(abs_v, radius)):
        if row.sum() <= r:
            out[i] = v[i]
        else:
            u = np.sort(row)[::-1]
            cssv = np.cumsum(u)
            rho = np.sum(u > (cssv - r) / np.arange(1, len(u) + 1))
            theta = max((cssv[rho - 1] - r) / rho, 0.0)
            out[i] = np.sign(v[i]) * np.maximum(abs_v[i] - theta, 0.0)
    return out


def get_theta_samples(idata, method):
    post = idata.posterior
    if method == "gap-shrink":
        return np.array(post["theta"]).reshape(-1, TARGET_P)
    elif method == "l1proximal":
        beta = np.array(post["beta"]).reshape(-1, TARGET_P)
        lam  = np.array(post["lam"]).ravel()[:, None]
        return np.sign(beta) * np.maximum(np.abs(beta) - lam, 0.0)
    elif method == "l1ball":
        beta   = np.array(post["beta"]).reshape(-1, TARGET_P)
        radius = np.array(post["radius"]).ravel()
        return project_l1ball_np(beta, radius)
    else:
        return np.array(post["theta"]).reshape(-1, TARGET_P)


# ── determine nonzero indices from rep 0 ─────────────────────────────────────
pat = os.path.join(RESULTS, f"rep{TARGET_REP:03d}_n{TARGET_N}_p{TARGET_P}_*.nc")
sel_idx = None
theta0_full = None

for fpath in sorted(glob.glob(pat)):
    try:
        idata = az.from_netcdf(fpath)
        attrs = dict(idata.attrs)
        if "theta0" in attrs:
            theta0_full = np.array(attrs["theta0"])
            nz = np.where(theta0_full != 0)[0]
            z  = np.where(theta0_full == 0)[0]
            sel_idx = np.concatenate([nz, z[:N_SHOW - len(nz)]])
            break
    except Exception:
        continue

if sel_idx is None:
    raise RuntimeError("Could not find theta0 for target rep/n/p")

nz_mask = theta0_full[sel_idx] != 0
coords  = np.arange(1, N_SHOW + 1)
x_labels = [str(i) for i in sel_idx]


def plot_one(method, alpha, label, color, fname):
    # find the matching file
    samps = None
    for fpath in glob.glob(pat):
        try:
            idata = az.from_netcdf(fpath)
        except Exception:
            continue
        attrs = dict(idata.attrs)
        if attrs.get("method") == method and str(attrs.get("alpha", "na")) == alpha:
            samps = get_theta_samples(idata, method)[:, sel_idx]
            break

    fig, ax = plt.subplots(figsize=(10, 6))

    if samps is None:
        ax.set_title(f"{label}  (no data)", fontsize=11)
    else:
        vp = ax.violinplot(
            [samps[:, j] for j in range(N_SHOW)],
            positions=coords,
            widths=0.7,
            showmedians=True,
            showextrema=False,
        )
        for body in vp["bodies"]:
            body.set_facecolor(color)
            body.set_alpha(0.6)
        vp["cmedians"].set_color("black")
        vp["cmedians"].set_linewidth(1.5)

        ax.scatter(coords, theta0_full[sel_idx], color="crimson", zorder=5,
                   s=200, marker="*", label="true θ₀")
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")

        for ci, is_nz in enumerate(nz_mask):
            if is_nz:
                ax.axvspan(coords[ci] - 0.45, coords[ci] + 0.45,
                           color="gold", alpha=0.15, zorder=0)

    # ax.set_title(...)
    ax.set_ylabel("θ", fontsize=28)
    ax.set_xticks(coords)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.tick_params(axis="y", labelsize=24)
    ax.legend(fontsize=24, loc="upper right")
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
