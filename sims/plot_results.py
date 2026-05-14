#!/usr/bin/env python
"""
Plot ESS/sec and MSE boxplots for Experiment 1 (sparse regression).
Run with:  mamba run -n leo python plot_results.py
"""

from jax import config
config.update("jax_enable_x64", True)

import glob, os
import numpy as np
import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

SIMS_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS   = os.path.join(SIMS_DIR, "results", "exp1")
PLOTS_DIR = os.path.join(SIMS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# Methods to include, in display order: (method_attr, alpha_attr, label, color)
METHOD_ORDER = [
    ("gap-shrink",          "1000", "Gap Shrinkage",                        "#2196F3"),
    ("gdp",                 "na",    "Gen. Double Pareto\n(Laplace cond.)",   "#795548"),
    ("gdp-marginal",        "na",    "Gen. Double Pareto\n(Marginal)",        "#FF5722"),
    ("l1ball",              "na",    "L1-ball projected",                     "#4CAF50"),
    ("bayes-lasso",         "na",    "Bayes lasso",                           "#9C27B0"),
]

KEY_TO_INFO = {(m, a): (lbl, col) for m, a, lbl, col in METHOD_ORDER}
SKIP_METHODS = {"gap-shrink-fixlam"}


# ── theta computation per method ─────────────────────────────────────────────

def project_l1ball_np(v, r):
    abs_v = np.abs(v)
    if abs_v.sum() <= r:
        return v.copy()
    u = np.sort(abs_v)[::-1]
    cssv = np.cumsum(u)
    rho = np.sum(u > (cssv - r) / np.arange(1, len(u) + 1))
    mu = max((cssv[rho - 1] - r) / rho, 0.0)
    return np.sign(v) * np.maximum(abs_v - mu, 0.0)


def get_theta_mean(post, method, p):
    """Return posterior mean of theta, shape (p,)."""
    if method in ("gap-shrink", "gap-shrink-exp-tail"):
        return np.array(post["theta"]).mean(axis=(0, 1))
    elif method == "l1proximal":
        beta = np.array(post["beta"]).reshape(-1, p)
        lam  = np.array(post["lam"]).ravel()[:, None]
        return (np.sign(beta) * np.maximum(np.abs(beta) - lam, 0.0)).mean(axis=0)
    elif method == "l1ball":
        beta   = np.array(post["beta"]).reshape(-1, p)
        radius = np.array(post["radius"]).ravel()
        samps  = np.array([project_l1ball_np(beta[i], radius[i])
                           for i in range(len(radius))])
        return samps.mean(axis=0)
    else:
        return np.array(post["theta"]).mean(axis=(0, 1))


# ── load all records ──────────────────────────────────────────────────────────

def load_records():
    records = []
    for fpath in sorted(glob.glob(os.path.join(RESULTS, "*.nc"))):
        try:
            idata = az.from_netcdf(fpath)
        except Exception:
            continue

        attrs   = dict(idata.attrs)
        method  = attrs.get("method", "unknown")
        alpha   = str(attrs.get("alpha", "na"))

        if method in SKIP_METHODS:
            continue
        if (method, alpha) not in KEY_TO_INFO:
            continue

        elapsed = float(attrs.get("elapsed_sec", np.nan))

        # ESS: minimum across all sampled variables
        try:
            ess_dict = az.ess(idata)
            ess_vals = np.concatenate([
                np.atleast_1d(np.array(v)).ravel()
                for v in ess_dict.data_vars.values()
            ])
            min_ess = float(np.nanmin(ess_vals))
        except Exception:
            min_ess = np.nan

        ess_sec = min_ess / elapsed if elapsed > 0 else np.nan

        # MSE
        mse = np.nan
        theta0_raw = attrs.get("theta0")
        if theta0_raw is not None:
            theta0 = np.array(theta0_raw)
            p = theta0.shape[0]
            try:
                theta_hat = get_theta_mean(idata.posterior, method, p)
                mse = float(np.mean((theta_hat - theta0) ** 2))
            except Exception:
                pass

        label, color = KEY_TO_INFO[(method, alpha)]
        records.append(dict(
            method=method, alpha=alpha, label=label, color=color,
            elapsed_sec=elapsed, ess_sec=ess_sec, mse=mse,
        ))
        print(f"  loaded: {os.path.basename(fpath)}  ess/s={ess_sec:.2f}  mse={mse:.4f}")

    return records


# ── plotting ──────────────────────────────────────────────────────────────────

def draw_boxplot(ax, groups, values, colors, ylabel, title, yscale="log"):
    positions = list(range(len(groups)))
    parts = ax.boxplot(
        values,
        positions=positions,
        patch_artist=True,
        widths=0.55,
        vert=False,
        medianprops=dict(color="black", linewidth=1.8),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker=".", markersize=3, alpha=0.5),
        showfliers=True,
    )
    for patch, color in zip(parts["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_yticks(positions)
    ax.set_yticklabels(groups, fontsize=26)
    ax.set_xlabel(ylabel, fontsize=28)
    # ax.set_title(title, fontsize=28, fontweight="bold")
    if yscale == "log":
        ax.set_xscale("log")
    else:
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.tick_params(axis="x", labelsize=24)
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)


def plot_exp1():
    print("Loading exp1 results...")
    records = load_records()
    if not records:
        print("No records found."); return

    import pandas as pd
    df = pd.DataFrame(records)

    # respect METHOD_ORDER for x-axis order
    label_order = [lbl for _, _, lbl, _ in METHOD_ORDER]

    for metric, ylabel, fname in [
        ("ess_sec", "ESS / sec  (log scale)", "exp1_ess_sec"),
        ("mse",     "MSE  (log scale)",        "exp1_mse"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 9))
        groups, vals, colors = [], [], []
        for lbl in label_order:
            sub = df[df["label"] == lbl][metric].dropna()
            if len(sub) == 0:
                continue
            groups.append(lbl)
            vals.append(sub.values)
            colors.append(df[df["label"] == lbl]["color"].iloc[0])

        if not groups:
            print(f"No data for {metric}"); plt.close(fig); continue

        draw_boxplot(ax, groups, vals, colors,
                     ylabel=ylabel,
                     title=f"Exp 1 — Sparse Regression (n=200, p=500, 5 reps)",
                     yscale="log")

        fig.tight_layout()
        out = os.path.join(PLOTS_DIR, f"{fname}.pdf")
        fig.savefig(out, bbox_inches="tight")
        fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
        print(f"saved {out}")
        plt.close(fig)


if __name__ == "__main__":
    plot_exp1()
    print(f"\nDone. Plots saved to {PLOTS_DIR}/")
