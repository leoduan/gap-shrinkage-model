from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    base = Path(__file__).resolve().parent
    cv_dir = base / "cv_roc_gap_fused_normal_5fold_w100_s100_t1"
    files = {
        "Gap-shrinkage": cv_dir / "gap_shrinkage_cv_roc.npz",
        "Fused lasso": cv_dir / "fused_lasso_cv_roc.npz",
        "Normal prior": cv_dir / "normal_prior_cv_roc.npz",
    }
    data = [np.load(path)["fold_aucs"] for path in files.values()]

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    bp = ax.boxplot(
        data,
        labels=list(files.keys()),
        patch_artist=True,
        widths=0.55,
        showfliers=True,
    )
    colors = ["#C43C39", "#2E6FBB", "#2A9D55"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
        patch.set_edgecolor("black")
        patch.set_linewidth(1.2)
    for median in bp["medians"]:
        median.set_color("black")
        median.set_linewidth(1.4)
    for whisker in bp["whiskers"]:
        whisker.set_color("black")
        whisker.set_linewidth(1.0)
    for cap in bp["caps"]:
        cap.set_color("black")
        cap.set_linewidth(1.0)

    for i, vals in enumerate(data, start=1):
        jitter = np.linspace(-0.08, 0.08, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, color="black", s=18, zorder=3)

    ax.set_ylabel("Fold AUC")
    ax.set_ylim(0.79, 0.86)
    ax.tick_params(axis="x", labelrotation=0)
    ax.grid(axis="y", color="#cccccc", linewidth=0.7, alpha=0.7)
    fig.tight_layout()
    fig.savefig(cv_dir / "cv_auc_boxplots.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
