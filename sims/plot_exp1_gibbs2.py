#!/usr/bin/env python
"""
Compare Gibbs samplers (gap-shrink, Bayes Lasso, GDP) against L1-ball (NUTS).
Produces:
  exp1_gibbs2_ess_mse.pdf  — ESS/sec and MSE boxplots (20 reps)
  exp1_gibbs2_coef.pdf     — coefficient violin plots (rep 0)
  exp1_gibbs2_acf.pdf      — ACF median ± 10-90 pct ribbons (rep 0)
Run with:  mamba run -n leo python plot_exp1_gibbs2.py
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
    ("gap-shrink-gibbs",   "1000", "Gap-shrink",    "#E91E63"),
    ("bayes-lasso-gibbs",  "na",   "Bayes Lasso",   "#9C27B0"),
    ("gdp-gibbs",          "na",   "GDP",            "#795548"),
    ("l1ball",             "na",   "L1-ball",        "#4CAF50"),
]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def project_l1ball_np(v, r):
    abs_v = np.abs(v)
    if abs_v.sum() <= r:
        return v.copy()
    u    = np.sort(abs_v)[::-1]
    cssv = np.cumsum(u)
    rho  = np.sum(u > (cssv - r) / np.arange(1, len(u) + 1))
    mu   = max((cssv[rho - 1] - r) / rho, 0.0)
    return np.sign(v) * np.maximum(abs_v - mu, 0.0)


def get_theta_hat(post, method):
    if method == "l1ball":
        beta   = np.array(post["beta"]).reshape(-1, TARGET_P)
        radius = np.array(post["radius"]).ravel()
        samps  = np.array([project_l1ball_np(beta[i], radius[i]) for i in range(len(radius))])
        return samps.mean(axis=0)
    else:
        return np.array(post["theta"]).mean(axis=(0, 1))


def get_theta_draws(post, method):
    """Return (S, p) array of posterior draws for theta."""
    if method == "l1ball":
        beta   = np.array(post["beta"]).reshape(-1, TARGET_P)
        radius = np.array(post["radius"]).ravel()
        return np.array([project_l1ball_np(beta[i], radius[i]) for i in range(len(radius))])
    else:
        return np.array(post["theta"]).reshape(-1, TARGET_P)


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
            ess_list.append(float(np.nanmedian(ess_vals)) / elapsed)
            theta0    = np.array(attrs["theta0"])
            theta_hat = get_theta_hat(idata.posterior, method)
            mse_list.append(float(np.mean((theta_hat - theta0) ** 2)))
        except Exception as e:
            print(f"  skipped {os.path.basename(fpath)}: {e}")
    return np.array(ess_list), np.array(mse_list)


def load_rep0(method, alpha):
    fname  = (f"rep{TARGET_REP:03d}_n{TARGET_N}_p{TARGET_P}"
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

fig1, axes1 = plt.subplots(1, 2, figsize=(10, 4))
for ax, data, xlabel in zip(axes1,
                             [ess_all, mse_all],
                             ["median ESS / sec  (log scale)", "MSE  (log scale)"]):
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

fig1.suptitle("Gibbs vs NUTS — n=200, p=500, 20 reps", fontsize=12)
fig1.tight_layout()
out1 = os.path.join(PLOTS_DIR, "exp1_gibbs2_ess_mse.pdf")
fig1.savefig(out1, bbox_inches="tight")
fig1.savefig(out1.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"saved {out1}")
plt.close(fig1)

# ─────────────────────────────────────────────────────────────────────────────
# Figure 1b: ESS/sec only (for paper)
# ─────────────────────────────────────────────────────────────────────────────
fig1b, ax1b = plt.subplots(1, 1, figsize=(5, 3.5))
positions = list(range(len(METHODS)))
parts = ax1b.boxplot(ess_all, positions=positions, patch_artist=True, widths=0.5, vert=False,
                     medianprops=dict(color="black", linewidth=1.8),
                     whiskerprops=dict(linewidth=1.2),
                     capprops=dict(linewidth=1.2),
                     flierprops=dict(marker=".", markersize=3, alpha=0.5))
for patch, c in zip(parts["boxes"], colors):
    patch.set_facecolor(c); patch.set_alpha(0.75)
ax1b.set_yticks(positions)
ax1b.set_yticklabels(labels, fontsize=11)
ax1b.set_xlabel("median ESS / sec  (log scale)", fontsize=11)
ax1b.set_xscale("log")
ax1b.invert_yaxis()
ax1b.grid(axis="x", linestyle="--", alpha=0.4)
ax1b.spines[["top", "right"]].set_visible(False)
fig1b.tight_layout()
out1b = os.path.join(PLOTS_DIR, "exp1_gibbs2_ess.pdf")
fig1b.savefig(out1b, bbox_inches="tight")
fig1b.savefig(out1b.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"saved {out1b}")
plt.close(fig1b)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2: Coefficient violin plots (rep 0)
# ─────────────────────────────────────────────────────────────────────────────
N_SHOW = 15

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

    fig2, axes2 = plt.subplots(1, len(METHODS), figsize=(6 * len(METHODS), 5), sharey=True)
    if len(METHODS) == 1:
        axes2 = [axes2]

    for ax, (method, alpha, label, color) in zip(axes2, METHODS):
        try:
            idata, post, theta0 = load_rep0(method, alpha)
            samps = get_theta_draws(post, method)[:, sel_idx]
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
                    ax.axvspan(coords[ci] - 0.45, coords[ci] + 0.45, color="gold", alpha=0.15, zorder=0)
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
    out2 = os.path.join(PLOTS_DIR, "exp1_gibbs2_coef.pdf")
    fig2.savefig(out2, bbox_inches="tight")
    fig2.savefig(out2.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
    print(f"saved {out2}")
    plt.close(fig2)

    # Individual panels for gap-shrink-gibbs, bayes-lasso-gibbs, and l1ball (for paper figure)
    for (method, alpha, label, color), fname_suffix in [
        (METHODS[0], "gap_shrink"),   # gap-shrink-gibbs
        (METHODS[1], "lasso"),        # bayes-lasso-gibbs
        (METHODS[3], "l1ball"),       # l1ball
    ]:
        figS, axS = plt.subplots(1, 1, figsize=(6, 3))
        try:
            idata, post, theta0 = load_rep0(method, alpha)
            samps = get_theta_draws(post, method)[:, sel_idx]
            vp = axS.violinplot([samps[:, j] for j in range(N_SHOW)],
                                positions=coords, widths=0.7,
                                showmedians=True, showextrema=False)
            for body in vp["bodies"]:
                body.set_facecolor(color); body.set_alpha(0.6)
            vp["cmedians"].set_color("black"); vp["cmedians"].set_linewidth(1.5)
            axS.scatter(coords, theta0_full[sel_idx], color="crimson", zorder=5,
                        s=100, marker="*", label="true $\\theta_0$")
            for ci, is_nz in enumerate(nz_mask):
                if is_nz:
                    axS.axvspan(coords[ci] - 0.45, coords[ci] + 0.45,
                                color="gold", alpha=0.15, zorder=0)
        except Exception as e:
            axS.set_title(f"no data: {e}", fontsize=10)
        axS.axhline(0, color="gray", linewidth=0.5, linestyle="--")
        axS.set_title(label, fontsize=12)
        axS.set_xticks(coords)
        axS.tick_params(axis="x", bottom=False, labelbottom=False)
        axS.set_ylabel("$\\theta$", fontsize=13)
        axS.legend(fontsize=10)
        axS.spines[["top", "right"]].set_visible(False)
        axS.grid(axis="y", linestyle="--", alpha=0.3)
        figS.tight_layout()
        outS = os.path.join(PLOTS_DIR, f"exp1_gibbs2_coef_{fname_suffix}.pdf")
        figS.savefig(outS, bbox_inches="tight")
        figS.savefig(outS.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
        print(f"saved {outS}")
        plt.close(figS)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2b: sigma trace plot (rep 0, all methods on one axes)
# ─────────────────────────────────────────────────────────────────────────────
fig_tr, axes_tr = plt.subplots(1, len(METHODS), figsize=(3.5 * len(METHODS), 2.5), sharey=True)
if len(METHODS) == 1:
    axes_tr = [axes_tr]

for ax, (method, alpha, label, color) in zip(axes_tr, METHODS):
    try:
        idata, post, _ = load_rep0(method, alpha)
        sigma_draws = np.array(post["sigma"]).ravel()
        ax.plot(sigma_draws, color=color, alpha=0.8, linewidth=0.6)
    except Exception as e:
        ax.set_title(f"no data: {e}", fontsize=9)
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("draw", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)

axes_tr[0].set_ylabel("$\\sigma$", fontsize=12)
fig_tr.tight_layout()
out_tr = os.path.join(PLOTS_DIR, "exp1_gibbs2_trace_sigma.pdf")
fig_tr.savefig(out_tr, bbox_inches="tight")
fig_tr.savefig(out_tr.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"saved {out_tr}")
plt.close(fig_tr)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3: ACF ribbons for theta (nonzero and zero coords, rep 0)
# ─────────────────────────────────────────────────────────────────────────────
N_LAGS = 40

fig3, axes3 = plt.subplots(len(METHODS), 2,
                            figsize=(12, 3.5 * len(METHODS)), squeeze=False)

for row, (method, alpha, label, color) in enumerate(METHODS):
    for col, (group, title) in enumerate([("active", "nonzero θ"), ("inactive", "zero θ")]):
        ax = axes3[row, col]
        try:
            idata, post, theta0 = load_rep0(method, alpha)
            theta_draws = get_theta_draws(post, method)
            active   = np.where(theta0 != 0)[0]
            inactive = np.where(theta0 == 0)[0][:20]
            idx = active if group == "active" else inactive

            acfs = []
            for j in idx:
                x   = theta_draws[:, j] - theta_draws[:, j].mean()
                var = (x * x).mean()
                if var < 1e-15:
                    continue
                acf_j = np.array([1.0] + [
                    float(np.correlate(x[lag:], x[:-lag])[0] / (len(x) - lag) / var)
                    for lag in range(1, N_LAGS + 1)
                ])
                acfs.append(acf_j)

            if acfs:
                acfs = np.array(acfs)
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

fig3.tight_layout()
out3 = os.path.join(PLOTS_DIR, "exp1_gibbs2_acf.pdf")
fig3.savefig(out3, bbox_inches="tight")
fig3.savefig(out3.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"saved {out3}")
plt.close(fig3)

# ─────────────────────────────────────────────────────────────────────────────
# Figure 3b: ACF for gap-shrink-gibbs only (for paper figure)
# ─────────────────────────────────────────────────────────────────────────────
method_gs, alpha_gs, label_gs, color_gs = METHODS[0]
fig3b, axes3b = plt.subplots(1, 2, figsize=(7, 2.8))
try:
    idata, post, theta0 = load_rep0(method_gs, alpha_gs)
    theta_draws = get_theta_draws(post, method_gs)
    active   = np.where(theta0 != 0)[0]
    inactive = np.where(theta0 == 0)[0][:20]
    for ax, idx, title in zip(axes3b,
                               [active, inactive],
                               ["nonzero $\\theta$", "zero $\\theta$"]):
        acfs = []
        for j in idx:
            x   = theta_draws[:, j] - theta_draws[:, j].mean()
            var = (x * x).mean()
            if var < 1e-15:
                continue
            acf_j = np.array([1.0] + [
                float(np.correlate(x[lag:], x[:-lag])[0] / (len(x) - lag) / var)
                for lag in range(1, N_LAGS + 1)
            ])
            acfs.append(acf_j)
        if acfs:
            acfs = np.array(acfs)
            lags = np.arange(N_LAGS + 1)
            med  = np.median(acfs, axis=0)
            lo   = np.percentile(acfs, 10, axis=0)
            hi   = np.percentile(acfs, 90, axis=0)
            ax.plot(lags, med, color=color_gs, linewidth=1.5)
            ax.fill_between(lags, lo, hi, color=color_gs, alpha=0.25, label="10–90 pct")
            ax.axhline(0, color="gray", linewidth=0.7, linestyle="--")
        ax.set_xlabel("lag", fontsize=11)
        ax.set_ylabel("ACF", fontsize=11)
        ax.set_title(f"{label_gs} — {title}", fontsize=11)
        ax.set_ylim(-0.2, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
except Exception as e:
    print(f"ACF gap-shrink panel failed: {e}")
fig3b.tight_layout()
out3b = os.path.join(PLOTS_DIR, "exp1_gibbs2_acf_gap_shrink.pdf")
fig3b.savefig(out3b, bbox_inches="tight")
fig3b.savefig(out3b.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"saved {out3b}")
plt.close(fig3b)

# ─────────────────────────────────────────────────────────────────────────────
# Figure 3c: ACF boxplot over 40 lags, pooled over all parameters (gap-shrink)
# ─────────────────────────────────────────────────────────────────────────────
N_LAGS_BOX = 40
fig3c, ax3c = plt.subplots(1, 1, figsize=(7, 3))
try:
    idata, post, theta0 = load_rep0(method_gs, alpha_gs)
    theta_draws = get_theta_draws(post, method_gs)   # (S, p)
    S = theta_draws.shape[0]
    sig_level = 1.96 / np.sqrt(S)

    # lag 0: ACF = 1 for all parameters
    acf_by_lag = [[1.0] * theta_draws.shape[1]]
    for k in range(N_LAGS_BOX):
        lag = k + 1
        vals = []
        for j in range(theta_draws.shape[1]):
            x   = theta_draws[:, j] - theta_draws[:, j].mean()
            var = float((x * x).mean())
            if var < 1e-15:
                continue
            acf_val = float(np.correlate(x[lag:], x[:-lag])[0] / (S - lag) / var)
            vals.append(acf_val)
        acf_by_lag.append(vals)

    lags = np.arange(0, N_LAGS_BOX + 1)
    parts = ax3c.boxplot(acf_by_lag, positions=lags, widths=0.6, patch_artist=True,
                         showfliers=False,
                         medianprops=dict(color="black", linewidth=1.2),
                         whiskerprops=dict(linewidth=0.8),
                         capprops=dict(linewidth=0.8),
                         boxprops=dict(linewidth=0.8))
    for patch in parts["boxes"]:
        patch.set_facecolor(color_gs); patch.set_alpha(0.65)
    ax3c.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax3c.set_xlabel("lag", fontsize=11)
    ax3c.set_ylabel("ACF", fontsize=11)
    ax3c.set_title(f"{label_gs} — ACF over all parameters", fontsize=11)
    ax3c.set_xlim(-0.5, N_LAGS_BOX + 0.5)
    ax3c.set_ylim(None, 1.0)
    tick_pos = np.arange(0, N_LAGS_BOX + 1, 10)
    ax3c.set_xticks(tick_pos)
    ax3c.set_xticklabels(tick_pos)
    ax3c.spines[["top", "right"]].set_visible(False)
except Exception as e:
    print(f"ACF boxplot failed: {e}")
fig3c.tight_layout()
out3c = os.path.join(PLOTS_DIR, "exp1_gibbs2_acf_boxplot_gap_shrink.pdf")
fig3c.savefig(out3c, bbox_inches="tight")
fig3c.savefig(out3c.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"saved {out3c}")
plt.close(fig3c)
