from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")
THIN = 10
DISPLAY_NAMES = {
    "total_spent": "Total spend",
    "total_quantity": "Total quantity",
    "avg_price": "Average price",
    "Q_2": "Q2",
    "Q_3": "Q3",
    "Q_4": "Q4",
    "region_Northeast": "Northeast",
    "region_South": "South",
    "region_West": "West",
}


def main() -> None:
    base = Path(__file__).resolve().parent
    chain_path = base / "v13_gap_betaweight_w1000_s10000_t1_posterior.npz"
    out_png = base / "gap_theta_predictor_violin.png"
    out_csv = base / "gap_theta_predictor_summary.csv"

    d = np.load(chain_path, allow_pickle=True)
    theta_full = d["theta"].astype(float)
    half = theta_full.shape[0] // 2
    theta = theta_full[half::THIN]
    cov_names = [str(x) for x in d["cov_names"]]

    theta_mean = theta.mean(axis=0)
    predictor_means = [theta_mean[:, k] for k in range(theta_mean.shape[1])]
    grand_means = [float(vals.mean()) for vals in predictor_means]
    across_sds = [float(vals.std(ddof=1)) for vals in predictor_means]

    pd.DataFrame(
        {
            "covariate": cov_names,
            "posterior_mean_across_categories": grand_means,
            "posterior_sd_across_categories": across_sds,
        }
    ).to_csv(out_csv, index=False)

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    positions = np.arange(1, len(cov_names) + 1)
    box = ax.boxplot(
        predictor_means,
        positions=positions,
        widths=0.6,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.2},
        whiskerprops={"color": "black", "linewidth": 0.8},
        capprops={"color": "black", "linewidth": 0.8},
        boxprops={"edgecolor": "black", "linewidth": 0.9},
    )

    for patch in box["boxes"]:
        patch.set_facecolor("#b7d4ea")
        patch.set_alpha(0.85)

    rng = np.random.default_rng(123)
    for pos, vals in zip(positions, predictor_means):
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(
            np.full(len(vals), pos) + jitter,
            vals,
            s=18,
            color="#444444",
            alpha=0.8,
            zorder=3,
            linewidths=0,
        )

    ax.scatter(positions, grand_means, color="#b22222", s=42, zorder=4)
    ax.axhline(0.0, color="black", lw=0.8, alpha=0.6)
    ax.set_xticks(positions)
    display_names = [DISPLAY_NAMES.get(name, name) for name in cov_names]
    ax.set_xticklabels(display_names, rotation=35, ha="right", fontsize=18)
    ax.set_xlim(0.4, len(cov_names) + 0.6)
    all_vals = np.concatenate(predictor_means)
    y_pad = 0.06 * (all_vals.max() - all_vals.min() + 1e-8)
    ax.set_ylim(all_vals.min() - y_pad, all_vals.max() + 2.8 * y_pad)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.tick_params(axis="y", labelsize=17)
    ax.grid(axis="y", color="#d9d9d9", lw=0.6, alpha=0.7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
