#!/usr/bin/env python
"""
Compare data-augmented Gibbs vs NUTS for gap-shrinkage prior (Experiment 1).
Produces:
  exp1_gibbs_ess_mse.pdf  — ESS/sec and MSE boxplots (20 reps)
  exp1_gibbs_coef.pdf     — coefficient violin plot (rep 0)
  exp1_gibbs_trace.pdf    — sigma trace (rep 0)
  exp1_gibbs_acf.pdf      — ACF boxplots over 40 lags
Run with:  mamba run -n leo python plot_exp1_gibbs.py
"""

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

TARGET_N   = 200
TARGET_P   = 500
TARGET_REP = 0

METHODS = [
    ("gap-shrink",       "1000", "Gap-shrink (NUTS)",               "#2196F3"),
    ("gap-shrink-gibbs", "1000", "Gap-shrink (Gibbs)",              "#E91E63"),
    ("gdp",              "na",   "Gen. Double Pareto\n(Laplace)",   "#795548"),
    ("gdp-marginal",     "na",   "Gen. Double Pareto\n(Marginal)",  "#FF5722"),
    ("l1ball",           "na",   "L1-ball projected",               "#4CAF50"),
    ("bayes-lasso",      "na",   "Bayes lasso",                     "#9C27B0"),
]


# ─────────────────────────────────────────────────────────────────────────────
# Load helpers
# ─────────────────────────────────────────────────────────────────────────────
def project_l1ball_np(v, r):
    abs_v = np.abs(v)
    if abs_v.sum() <= r:
        return v.copy()
    u = np.sort(abs_v)[::-1]
    cssv = np.cumsum(u)
    rho = np.sum(u > (cssv - r) / np.arange(1, len(u) + 1))
    mu = max((cssv[rho - 1] - r) / rho, 0.0)
    return np.sign(v) * np.maximum(abs_v - mu, 0.0)


def get_theta_hat(post, method):
    if method == "l1proximal":
        beta = np.array(post["beta"]).reshape(-1, TARGET_P)
        lam  = np.array(post["lam"]).ravel()[:, None]
        return (np.sign(beta) * np.maximum(np.abs(beta) - lam, 0.0)).mean(axis=0)
    elif method == "l1ball":
        beta   = np.array(post["beta"]).reshape(-1, TARGET_P)
        radius = np.array(post["radius"]).ravel()
        samps  = np.array([project_l1ball_np(beta[i], radius[i]) for i in range(len(radius))])
        return samps.mean(axis=0)
    else:
        return np.array(post["theta"]).mean(axis=(0, 1))


def load_summary(method, alpha):
    ess_list, mse_list = [], []
    pat = os.path.join(RESULTS, f"rep*_n{TARGET_N}_p{TARGET_P}_method{method}_alpha{alpha}.nc")
    for fpath in sorted(glob.glob(pat)):
        try:
            idata   = az.from_netcdf(fpath)
            attrs   = dict(idata.attrs)
            elapsed = float(attrs["elapsed_sec"])
            ess_d   = az.ess(idata)
            ess_vals = np.concatenate([np.atleast_1d(np.array(v)).ravel()
                                       for v in ess_d.data_vars.values()])
            ess_list.append(float(np.nanmin(ess_vals)) / elapsed)
            theta0    = np.array(attrs["theta0"])
            theta_hat = get_theta_hat(idata.posterior, method)
            mse_list.append(float(np.mean((theta_hat - theta0) ** 2)))
        except Exception as e:
            print(f"  skipped {os.path.basename(fpath)}: {e}")
    return np.array(ess_list), np.array(mse_list)


def load_rep0(method, alpha):
    fname = (f"rep{TARGET_REP:03d}_n{TARGET_N}_p{TARGET_P}"
             f"_method{method}_alpha{alpha}.nc")
    idata  = az.from_netcdf(os.path.join(RESULTS, fname))
    post   = idata.posterior
    attrs  = dict(idata.attrs)
    theta0 = np.array(attrs["theta0"])
    return idata, post, theta0


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1: ESS/sec and MSE boxplots
# ─────────────────────────────────────────────────────────────────────────────
labels = [m[2] for m in METHODS]
colors = [m[3] for m in METHODS]

ess_all, mse_all = [], []
for method, alpha, label, color in METHODS:
    e, m = load_summary(method, alpha)
    ess_all.append(e)
    mse_all.append(m)
    if len(e):
        print(f"{label:28s}  ESS/s median={np.median(e):.3f}  MSE median={np.median(m):.4f}")
    else:
        print(f"{label:28s}  no data")

fig1, axes1 = plt.subplots(1, 2, figsize=(11, 4))
for ax, data, xlabel in zip(axes1,
                             [ess_all, mse_all],
                             ["min ESS / sec  (log scale)", "MSE  (log scale)"]):
    positions = list(range(len(METHODS)))
    parts = ax.boxplot(data, positions=positions, patch_artist=True, widths=0.5, vert=False,
                       medianprops=dict(color="black", linewidth=1.8),
                       whiskerprops=dict(linewidth=1.2),
                       capprops=dict(linewidth=1.2),
                       flierprops=dict(marker=".", markersize=3, alpha=0.5))
    for patch, c in zip(parts["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=12)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)

fig1.suptitle(f"Gap-shrink: Gibbs vs NUTS — n=200, p=500, α=1000, 20 reps", fontsize=12)
fig1.tight_layout()
out1 = os.path.join(PLOTS_DIR, "exp1_gibbs_ess_mse.pdf")
fig1.savefig(out1, bbox_inches="tight")
fig1.savefig(out1.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"saved {out1}")
plt.close(fig1)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2: Coefficient violin plots (rep 0)
# ─────────────────────────────────────────────────────────────────────────────
N_SHOW = 15

# Determine selected indices from any matching file
sel_idx = None
theta0_full = None
for fpath in sorted(glob.glob(os.path.join(RESULTS, f"rep{TARGET_REP:03d}_n{TARGET_N}_p{TARGET_P}_*.nc"))):
    try:
        idata = az.from_netcdf(fpath)
        theta0_full = np.array(dict(idata.attrs)["theta0"])
        nz = np.where(theta0_full != 0)[0]
        z  = np.where(theta0_full == 0)[0]
        sel_idx = np.concatenate([nz, z[:N_SHOW - len(nz)]])
        break
    except Exception:
        continue

if sel_idx is None:
    print("Could not determine sel_idx; skipping coef plot")
else:
    nz_mask = theta0_full[sel_idx] != 0
    coords  = np.arange(1, N_SHOW + 1)

    fig2, axes2 = plt.subplots(1, len(METHODS), figsize=(7 * len(METHODS), 5), sharey=True)
    if len(METHODS) == 1:
        axes2 = [axes2]

    for ax, (method, alpha, label, color) in zip(axes2, METHODS):
        try:
            idata, post, theta0 = load_rep0(method, alpha)
            samps = np.array(post["theta"]).reshape(-1, TARGET_P)[:, sel_idx]
            vp = ax.violinplot([samps[:, j] for j in range(N_SHOW)],
                               positions=coords, widths=0.7,
                               showmedians=True, showextrema=False)
            for body in vp["bodies"]:
                body.set_facecolor(color); body.set_alpha(0.6)
            vp["cmedians"].set_color("black"); vp["cmedians"].set_linewidth(1.5)
            ax.scatter(coords, theta0_full[sel_idx], color="crimson", zorder=5,
                       s=150, marker="*", label="true θ₀")
            for ci, is_nz in enumerate(nz_mask):
                if is_nz:
                    ax.axvspan(coords[ci]-0.45, coords[ci]+0.45, color="gold", alpha=0.15, zorder=0)
        except Exception as e:
            ax.set_title(f"{label}\n(no data: {e})", fontsize=10)
        ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        ax.set_title(label, fontsize=12)
        ax.set_xticks(coords)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        ax.set_ylabel("θ", fontsize=14)
        ax.legend(fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig2.suptitle(f"Posterior coefficient distributions — rep {TARGET_REP}", fontsize=12)
    fig2.tight_layout()
    out2 = os.path.join(PLOTS_DIR, "exp1_gibbs_coef.pdf")
    fig2.savefig(out2, bbox_inches="tight")
    fig2.savefig(out2.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    print(f"saved {out2}")
    plt.close(fig2)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3: sigma trace plot (rep 0)
# ─────────────────────────────────────────────────────────────────────────────
fig3, axes3 = plt.subplots(1, len(METHODS), figsize=(7 * len(METHODS), 3), sharey=True)
if len(METHODS) == 1:
    axes3 = [axes3]

for ax, (method, alpha, label, color) in zip(axes3, METHODS):
    try:
        idata, post, _ = load_rep0(method, alpha)
        sigma_draws = np.array(post["sigma"]).ravel()
        ax.plot(sigma_draws, color=color, alpha=0.8, linewidth=0.6)
        ax.set_xlabel("draw", fontsize=11)
    except Exception as e:
        ax.set_title(f"no data: {e}", fontsize=9)
    ax.set_title(label, fontsize=12)
    ax.set_ylabel("σ", fontsize=13)
    ax.spines[["top", "right"]].set_visible(False)

fig3.suptitle(f"σ trace — rep {TARGET_REP}", fontsize=12)
fig3.tight_layout()
out3 = os.path.join(PLOTS_DIR, "exp1_gibbs_trace.pdf")
fig3.savefig(out3, bbox_inches="tight")
fig3.savefig(out3.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"saved {out3}")
plt.close(fig3)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4: ACF boxplots for theta (nonzero and zero coords, rep 0)
# ─────────────────────────────────────────────────────────────────────────────
N_LAGS = 40

fig4, axes4 = plt.subplots(len(METHODS), 2,
                             figsize=(12, 3.5 * len(METHODS)), squeeze=False)

for row, (method, alpha, label, color) in enumerate(METHODS):
    for col, (group, title) in enumerate([("active", "nonzero θ"), ("inactive", "zero θ")]):
        ax = axes4[row, col]
        try:
            idata, post, theta0 = load_rep0(method, alpha)
            theta_draws = np.array(post["theta"]).reshape(-1, TARGET_P)
            active   = np.where(theta0 != 0)[0]
            inactive = np.where(theta0 == 0)[0][:20]
            idx = active if group == "active" else inactive

            acfs = []
            for j in idx:
                x = theta_draws[:, j] - theta_draws[:, j].mean()
                var = (x * x).mean()
                if var < 1e-15:
                    continue
                acf_j = np.array([1.0] + [
                    float(np.correlate(x[lag:], x[:-lag])[0] / (len(x) - lag) / var)
                    for lag in range(1, N_LAGS + 1)
                ])
                acfs.append(acf_j)

            if acfs:
                acfs = np.array(acfs)   # (n_coords, N_LAGS+1)
                lags = np.arange(N_LAGS + 1)
                med  = np.median(acfs, axis=0)
                lo   = np.percentile(acfs, 10, axis=0)
                hi   = np.percentile(acfs, 90, axis=0)
                ax.plot(lags, med, color=color, linewidth=1.5)
                ax.fill_between(lags, lo, hi, color=color, alpha=0.25, label="10–90 pct")
                ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
        except Exception as e:
            ax.set_title(f"no data: {e}", fontsize=9)

        ax.set_xlabel("lag", fontsize=11)
        ax.set_ylabel("ACF", fontsize=11)
        ax.set_title(f"{label} — {title}", fontsize=11)
        ax.set_ylim(-0.2, 1.05)
        ax.spines[["top", "right"]].set_visible(False)

fig4.tight_layout()
out4 = os.path.join(PLOTS_DIR, "exp1_gibbs_acf.pdf")
fig4.savefig(out4, bbox_inches="tight")
fig4.savefig(out4.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"saved {out4}")
plt.close(fig4)
