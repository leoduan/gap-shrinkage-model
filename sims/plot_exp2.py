#!/usr/bin/env python
"""
Plot ESS/sec and MSE boxplots for Experiment 2 (Group Sparsity).
Run with:  mamba run -n leo python plot_exp2.py
"""

from jax import config
config.update("jax_enable_x64", True)

import glob, os
import numpy as np
import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_results import draw_boxplot

SIMS_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS   = os.path.join(SIMS_DIR, "results", "exp2")
PLOTS_DIR = os.path.join(SIMS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

N_GROUPS = 3
GROUP_SZ = 20
P = N_GROUPS * GROUP_SZ
GROUPS = [list(range(g * GROUP_SZ, (g + 1) * GROUP_SZ)) for g in range(N_GROUPS)]

METHOD_ORDER = [
    ("gap-shrink-group",  "1000", "Gap Shrinkage",       "#2196F3"),
    ("exact-group-proj",  "na",   "Exact Group Proj.",   "#4CAF50"),
    ("group-horseshoe",   "na",   "Group Horseshoe",     "#FF9800"),
    ("group-lasso-bayes", "na",   "Group LASSO",         "#9C27B0"),
]
KEY_TO_INFO = {(m, a): (lbl, col) for m, a, lbl, col in METHOD_ORDER}


def get_theta_mean(post, method, p):
    """Return posterior mean of theta, shape (p,)."""
    if method == "gap-shrink-group":
        # theta = beta - u_full,  u_j = lam * tanh(||u_raw_j||) / ||u_raw_j|| * u_raw_j
        beta = np.array(post["beta"]).reshape(-1, p)          # (S, p)
        lam  = np.array(post["lam"]).ravel()[:, None]   # (S, 1)
        u_parts = []
        for j in range(N_GROUPS):
            u_raw_j = np.array(post[f"u_raw_{j}"]).reshape(-1, GROUP_SZ)  # (S, sz)
            norms   = np.linalg.norm(u_raw_j, axis=1, keepdims=True) + 1e-10
            u_j     = lam * np.tanh(norms) / norms * u_raw_j
            u_parts.append(u_j)
        u_full = np.concatenate(u_parts, axis=1)
        return (beta - u_full).mean(axis=0)
    elif method == "exact-group-proj":
        # theta_j = beta_j * min(1, lam / ||beta_j||)
        beta = np.array(post["beta"]).reshape(-1, p)
        lam  = np.array(post["lam"]).ravel()
        theta_parts = []
        for j in range(N_GROUPS):
            beta_j = beta[:, j * GROUP_SZ:(j + 1) * GROUP_SZ]
            norms  = np.linalg.norm(beta_j, axis=1, keepdims=True) + 1e-10
            theta_j = np.maximum(1.0 - lam[:, None] / norms, 0.0) * beta_j
            theta_parts.append(theta_j)
        return np.concatenate(theta_parts, axis=1).mean(axis=0)
    else:
        # group-horseshoe and group-lasso-bayes store theta_0, theta_1, theta_2
        parts = []
        for j in range(N_GROUPS):
            t_j = np.array(post[f"theta_{j}"]).reshape(-1, GROUP_SZ)
            parts.append(t_j)
        return np.concatenate(parts, axis=1).mean(axis=0)


def load_records():
    records = []
    for fpath in sorted(glob.glob(os.path.join(RESULTS, "*.nc"))):
        try:
            idata = az.from_netcdf(fpath)
        except Exception:
            continue

        attrs  = dict(idata.attrs)
        method = attrs.get("method", "unknown")
        alpha  = str(attrs.get("alpha", "na"))

        if (method, alpha) not in KEY_TO_INFO:
            continue

        elapsed = float(attrs.get("elapsed_sec", np.nan))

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

        mse = np.nan
        theta0_raw = attrs.get("theta0")
        if theta0_raw is not None:
            theta0 = np.array(theta0_raw)
            try:
                theta_hat = get_theta_mean(idata.posterior, method, P)
                # group-level truncation: zero out groups whose posterior-mean
                # norm is below threshold (allows exact zeros for sparse methods)
                THRESH = 0.5
                theta_trunc = theta_hat.copy()
                for j in range(N_GROUPS):
                    sl = slice(j * GROUP_SZ, (j + 1) * GROUP_SZ)
                    if np.linalg.norm(theta_trunc[sl]) < THRESH:
                        theta_trunc[sl] = 0.0
                mse = float(np.mean((theta_trunc - theta0) ** 2))
            except Exception:
                pass

        label, color = KEY_TO_INFO[(method, alpha)]
        records.append(dict(
            method=method, alpha=alpha, label=label, color=color,
            elapsed_sec=elapsed, ess_sec=ess_sec, mse=mse,
        ))
        print(f"  loaded: {os.path.basename(fpath)}  ess/s={ess_sec:.2f}  mse={mse:.4f}")

    return records


def plot_exp2():
    print("Loading exp2 results...")
    records = load_records()
    if not records:
        print("No records found."); return

    import pandas as pd
    df = pd.DataFrame(records)

    label_order = [lbl for _, _, lbl, _ in METHOD_ORDER]

    for metric, ylabel, fname in [
        ("ess_sec", "ESS / sec  (log scale)", "exp2_ess_sec"),
        ("mse",     "MSE  (log scale)",        "exp2_mse"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 6))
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
                     title=f"Exp 2 — Group Sparsity (n=300, p=60)",
                     yscale="log")

        fig.tight_layout()
        out = os.path.join(PLOTS_DIR, f"{fname}.pdf")
        fig.savefig(out, bbox_inches="tight")
        fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
        print(f"saved {out}")
        plt.close(fig)


if __name__ == "__main__":
    plot_exp2()
    print(f"\nDone. Plots saved to {PLOTS_DIR}/")
