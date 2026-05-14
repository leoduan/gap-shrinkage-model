from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")


THRESH = 0.05
THIN = 10
CMAP = "coolwarm"
ORDERED_DEPTS = [
    "ALCOHOLIC BEVERAGES",
    "DAIRY",
    "DELI",
    "FRESH PRODUCE",
    "FROZEN FOODS",
    "PACKAGED MEAT",
]
SELECTED_COVS = ["total_quantity", "avg_price", "Q_3", "region_West"]


def main() -> None:
    base = Path(__file__).resolve().parent
    chain_path = base / "v12_probit_ig21_d5_w1000_s10000_t1_posterior.npz"
    outdir = base / "pairwise_absdiff_heatmaps_by_department_thin10_coolwarm_thresholded_005"
    outdir.mkdir(exist_ok=True)

    d = np.load(chain_path, allow_pickle=True)
    theta = d["theta"][::THIN]
    category_cols = [str(x) for x in d["category_cols"]]
    dept_list = [str(x) for x in d["dept_list"]]
    cov_names = [str(x) for x in d["cov_names"]]

    order: list[int] = []
    bounds: list[int] = []
    start = 0
    for dept in ORDERED_DEPTS:
        idx = [i for i, dpt in enumerate(dept_list) if dpt == dept]
        idx = sorted(idx, key=lambda i: category_cols[i])
        order.extend(idx)
        start += len(idx)
        bounds.append(start)

    cats = [category_cols[i] for i in order]
    post_mean = theta.mean(axis=0)[order]

    mats: list[np.ndarray] = []
    for k in range(len(cov_names)):
        vals = post_mean[:, k]
        mat = np.abs(vals[:, None] - vals[None, :])
        mat[mat < THRESH] = 0.0
        mats.append(mat)

    for cov, mat in zip(cov_names, mats):
        vmax = float(mat.max()) if float(mat.max()) > 0 else 1.0
        fig, ax = plt.subplots(figsize=(9.8, 8.6))
        im = ax.imshow(mat, cmap=CMAP, vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(cats, rotation=90, fontsize=10)
        ax.set_yticks(range(len(cats)))
        ax.set_yticklabels(cats, fontsize=10)
        for b in bounds[:-1]:
            ax.axhline(b - 0.5, color="white", lw=1.5)
            ax.axvline(b - 0.5, color="white", lw=1.5)
            ax.axhline(b - 0.5, color="black", lw=0.6)
            ax.axvline(b - 0.5, color="black", lw=0.6)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(outdir / f"pairwise_absdiff_{cov}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12), constrained_layout=True)
    for idx, (ax, cov) in enumerate(zip(axes.ravel(), SELECTED_COVS)):
        k = cov_names.index(cov)
        mat = mats[k]
        vmax = float(mat.max()) if float(mat.max()) > 0 else 1.0
        im = ax.imshow(mat, cmap=CMAP, vmin=0, vmax=vmax, aspect="auto")
        row, col = divmod(idx, 2)
        ax.set_xticks(range(len(cats)))
        ax.set_yticks(range(len(cats)))
        if row == 1:
            ax.set_xticklabels(cats, rotation=90, fontsize=9)
        else:
            ax.set_xticklabels([])
        if col == 0:
            ax.set_yticklabels(cats, fontsize=9)
        else:
            ax.set_yticklabels([])
        for b in bounds[:-1]:
            ax.axhline(b - 0.5, color="white", lw=1.2)
            ax.axvline(b - 0.5, color="white", lw=1.2)
            ax.axhline(b - 0.5, color="black", lw=0.5)
            ax.axvline(b - 0.5, color="black", lw=0.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.savefig(outdir / "pairwise_absdiff_selected_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    np.savez_compressed(
        outdir / "thresholded_absdiff_matrices.npz",
        **{cov: mat.astype(np.float32) for cov, mat in zip(cov_names, mats)},
    )
    print(outdir)


if __name__ == "__main__":
    main()
