#!/usr/bin/env python
"""
Compare gap-shrink variants: no-log, +log, reparm.
Figure 1: ESS/sec and MSE boxplots across 20 reps.
Figure 2: Marginal posterior distributions for rep 0 (sigma, lam, |theta|, |v|/|u_raw|, gap).
Run with:  mamba run -n leo python plot_compare_logterm.py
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

TARGET_REP = 0
TARGET_N   = 200
TARGET_P   = 500
ALPHA      = 1000

METHODS = [
    ("gap-shrink",        str(ALPHA), "No log(λ)",   "#2196F3"),
    ("gap-shrink-log",    str(ALPHA), "+p·log(λ)",   "#FF5722"),
    ("gap-shrink-reparm", str(ALPHA), "reparm+log",  "#4CAF50"),
]


# ── ESS/sec and MSE across all reps ──────────────────────────────────────────

def load_summary(method, alpha):
    ess_list, mse_list = [], []
    pat = os.path.join(RESULTS, f"rep*_n{TARGET_N}_p{TARGET_P}_method{method}_alpha{alpha}.nc")
    for fpath in sorted(glob.glob(pat)):
        try:
            idata   = az.from_netcdf(fpath)
            attrs   = dict(idata.attrs)
            elapsed = float(attrs["elapsed_sec"])
            ess_dict = az.ess(idata)
            ess_vals = np.concatenate([np.atleast_1d(np.array(v)).ravel()
                                       for v in ess_dict.data_vars.values()])
            ess_list.append(float(np.nanmin(ess_vals)) / elapsed)
            theta0   = np.array(attrs["theta0"])
            theta_hat = np.array(idata.posterior["theta"]).mean(axis=(0, 1))
            mse_list.append(float(np.mean((theta_hat - theta0) ** 2)))
        except Exception as e:
            print(f"  skipped {os.path.basename(fpath)}: {e}")
    return np.array(ess_list), np.array(mse_list)


# ── parameter distributions for one rep ──────────────────────────────────────

def load_rep(method, alpha):
    fname = (f"rep{TARGET_REP:03d}_n{TARGET_N}_p{TARGET_P}"
             f"_method{method}_alpha{alpha}.nc")
    idata  = az.from_netcdf(os.path.join(RESULTS, fname))
    post   = idata.posterior
    attrs  = dict(idata.attrs)
    theta0 = np.array(attrs["theta0"])
    active   = np.where(theta0 != 0)[0]
    inactive = np.where(theta0 == 0)[0][:20]

    s = {}
    s["sigma"]   = np.array(post["sigma"]).ravel()
    lam_raw      = np.array(post["lam_raw"]).ravel()
    s["lam_raw"] = lam_raw
    s["lam"]     = s["sigma"] * lam_raw
    theta        = np.array(post["theta"]).reshape(-1, TARGET_P)
    s["abs_theta_active"]   = np.abs(theta[:, active]).ravel()
    s["abs_theta_inactive"] = np.abs(theta[:, inactive]).ravel()

    # dual variable: v for reparm, u_raw for others
    if "v" in post:
        v = np.array(post["v"]).reshape(-1, TARGET_P)
        s["dual_active"]   = np.abs(v[:, active]).ravel()
        s["dual_inactive"] = np.abs(v[:, inactive]).ravel()
        s["dual_label"]    = "|v|"
    else:
        u = np.array(post["u_raw"]).reshape(-1, TARGET_P)
        s["dual_active"]   = np.abs(u[:, active]).ravel()
        s["dual_inactive"] = np.abs(u[:, inactive]).ravel()
        s["dual_label"]    = "|u_raw|"

    u_raw_eff = (np.sign(v) * (1 - np.abs(v))
                 if "v" in post
                 else np.array(post["u_raw"]).reshape(-1, TARGET_P))
    s["gap"] = np.sum((1.0 - np.abs(u_raw_eff)) * np.abs(theta), axis=1)
    return s


# ── Figure 1: ESS/sec and MSE boxplots ───────────────────────────────────────

labels = [m[2] for m in METHODS]
colors = [m[3] for m in METHODS]

ess_all, mse_all = [], []
for method, alpha, label, color in METHODS:
    e, m = load_summary(method, alpha)
    ess_all.append(e)
    mse_all.append(m)
    print(f"{label:15s}  ESS/s median={np.median(e):.3f}  MSE median={np.median(m):.4f}")

fig1, axes1 = plt.subplots(1, 2, figsize=(11, 5))

for ax, data, xlabel in zip(axes1,
                             [ess_all, mse_all],
                             ["min ESS / sec  (log scale)", "MSE  (log scale)"]):
    positions = list(range(len(METHODS)))
    parts = ax.boxplot(data, positions=positions, patch_artist=True,
                       widths=0.5, vert=False,
                       medianprops=dict(color="black", linewidth=1.8),
                       whiskerprops=dict(linewidth=1.2),
                       capprops=dict(linewidth=1.2),
                       flierprops=dict(marker=".", markersize=3, alpha=0.5))
    for patch, color in zip(parts["boxes"], colors):
        patch.set_facecolor(color); patch.set_alpha(0.75)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=13)
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_xscale("log")
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)

fig1.suptitle(f"Gap-shrink variants — n=200, p=500, α={ALPHA}, 20 reps", fontsize=13)
fig1.tight_layout()
out1 = os.path.join(PLOTS_DIR, "exp1_compare_variants_boxplot.pdf")
fig1.savefig(out1, bbox_inches="tight")
fig1.savefig(out1.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"saved {out1}")
plt.close(fig1)


# ── Figure 2: parameter distributions for rep 0 ──────────────────────────────

rep_data = {}
for method, alpha, label, color in METHODS:
    try:
        rep_data[(method, alpha)] = load_rep(method, alpha)
        print(f"Loaded rep {TARGET_REP}: {label}")
    except Exception as e:
        print(f"Could not load {label}: {e}")

PANELS = [
    ("sigma",              "σ"),
    ("lam_raw",            "λ_raw"),
    ("lam",                "λ = σ·λ_raw"),
    ("abs_theta_active",   "|θ| active"),
    ("abs_theta_inactive", "|θ| inactive"),
    ("dual_active",        "|dual| active"),
    ("dual_inactive",      "|dual| inactive"),
    ("gap",                "FY gap (per sample)"),
]

fig2, axes2 = plt.subplots(2, 4, figsize=(18, 8))
axes2 = axes2.ravel()

for ax, (key, xlabel) in zip(axes2, PANELS):
    for method, alpha, label, color in METHODS:
        if (method, alpha) not in rep_data:
            continue
        vals = rep_data[(method, alpha)][key]
        vals = vals[np.isfinite(vals)]
        ax.hist(vals, bins=60, density=True, alpha=0.55, color=color, label=label)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel("density", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=9)

# label dual variable axes with per-method names
for method, alpha, label, color in METHODS:
    if (method, alpha) in rep_data:
        dlabel = rep_data[(method, alpha)]["dual_label"]
        break

fig2.suptitle(f"Parameter distributions — rep {TARGET_REP}, α={ALPHA}", fontsize=13)
fig2.tight_layout()
out2 = os.path.join(PLOTS_DIR, "exp1_compare_variants_params.pdf")
fig2.savefig(out2, bbox_inches="tight")
fig2.savefig(out2.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"saved {out2}")
plt.close(fig2)
