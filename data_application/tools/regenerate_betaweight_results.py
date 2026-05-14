from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.metrics import auc, roc_curve


os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")

THIN = 10
THRESH = 0.05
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


def ordered_indices(category_cols: list[str], dept_list: list[str]) -> tuple[np.ndarray, list[int]]:
    order: list[int] = []
    bounds: list[int] = []
    count = 0
    for dept in ORDERED_DEPTS:
        idx = [i for i, dpt in enumerate(dept_list) if dpt == dept]
        idx = sorted(idx, key=lambda i: category_cols[i])
        order.extend(idx)
        count += len(idx)
        bounds.append(count)
    return np.array(order, dtype=int), bounds[:-1]


def acf1(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    den = np.dot(x, x)
    if den <= 0:
        return float("nan")
    return float(np.dot(x[:-1], x[1:]) / den)


def ess(x: np.ndarray, max_lag: int = 200) -> float:
    x = np.asarray(x, dtype=float)
    n = len(x)
    x = x - x.mean()
    var = np.dot(x, x) / n
    if var <= 0:
        return float(n)
    rho: list[float] = []
    for lag in range(1, min(max_lag, n - 1) + 1):
        r = np.dot(x[:-lag], x[lag:]) / ((n - lag) * var)
        rho.append(float(r))
    s = 0.0
    for k in range(0, len(rho) - 1, 2):
        pair = rho[k] + rho[k + 1]
        if pair < 0:
            break
        s += pair
    return float(n / (1 + 2 * s))


def thresholded_absdiff(theta_mean: np.ndarray, k: int, order: np.ndarray) -> np.ndarray:
    vals = theta_mean[:, k]
    mat = np.abs(vals[:, None] - vals[None, :])
    mat[mat < THRESH] = 0.0
    return mat[np.ix_(order, order)]


def draw_heatmap(ax, mat: np.ndarray, bounds: list[int], labels: list[str] | None = None, vmax: float | None = None) -> None:
    ax.imshow(mat, cmap=CMAP, vmin=0, vmax=vmax, aspect="auto")
    if labels is None:
        ax.set_xticks([])
        ax.set_yticks([])
    else:
        n = len(labels)
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, rotation=90, fontsize=10)
        ax.set_yticks(range(n))
        ax.set_yticklabels(labels, fontsize=10)
    for b in bounds:
        ax.axhline(b - 0.5, color="white", lw=1.2)
        ax.axvline(b - 0.5, color="white", lw=1.2)
        ax.axhline(b - 0.5, color="black", lw=0.5)
        ax.axvline(b - 0.5, color="black", lw=0.5)


def main() -> None:
    base = Path(__file__).resolve().parent
    files = {
        "gap_shrinkage": base / "v13_gap_betaweight_w1000_s10000_t1_posterior.npz",
        "fused_lasso": base / "v13_fused_betaweight_w1000_s10000_t1_posterior.npz",
        "normal_prior": base / "normal_probit_w1000_s10000_t1_posterior.npz",
    }
    for path in files.values():
        if not path.exists():
            raise FileNotFoundError(path)

    out_three = base / "comparison_gap_fused_normal"
    out_two = base / "comparison_pairwise_absdiff_thresholded_005_thin10"
    out_gap = base / "pairwise_absdiff_heatmaps_by_department_thin10_coolwarm_thresholded_005"
    out_roc = base / "roc_comparison_gap_vs_fused"
    for outdir in [out_three, out_two, out_gap, out_roc]:
        outdir.mkdir(exist_ok=True)

    results: dict[str, dict[str, object]] = {}
    rows_auc: list[dict[str, float | str]] = []
    rows_theta: list[dict[str, float | str]] = []
    rows_mixing: list[dict[str, float | str]] = []

    for name, path in files.items():
        d = np.load(path, allow_pickle=True)
        theta = d["theta"].astype(float)
        W = d["W"].astype(float)
        gamma = d["gamma"].astype(float)
        X = d["X"].astype(float)
        Y = d["Y"].astype(float)
        h_idx = d["h_idx"].astype(int)
        cov_names = [str(x) for x in d["cov_names"]]
        category_cols = [str(x) for x in d["category_cols"]]
        dept_list = [str(x) for x in d["dept_list"]]
        order, bounds = ordered_indices(category_cols, dept_list)

        theta_mean = theta.mean(axis=0)
        theta_sd = theta.std(axis=0, ddof=1)
        eta = np.einsum("shq,scq->shc", gamma, W)
        eta_mean_by_house = eta.mean(axis=0)
        mu = X @ theta_mean.T + eta_mean_by_house[h_idx]
        prob = ndtr(mu)
        fpr, tpr, _ = roc_curve(Y.ravel(), prob.ravel())
        auc_val = auc(fpr, tpr)

        results[name] = {
            "theta": theta,
            "theta_mean": theta_mean,
            "cov_names": cov_names,
            "category_cols": category_cols,
            "dept_list": dept_list,
            "order": order,
            "bounds": bounds,
            "fpr": fpr,
            "tpr": tpr,
            "auc": auc_val,
        }

        row_auc = {"model": name, "auc": float(auc_val)}
        rows_auc.append(row_auc)

        row_theta = {
            "model": name,
            "median_theta_sd": float(np.median(theta_sd)),
            "median_abs_theta_mean": float(np.median(np.abs(theta_mean))),
        }
        for cov in ["total_spent", "total_quantity", "avg_price", "Q_4", "region_South"]:
            row_theta[f"{cov}_across_cat_sd"] = float(theta_mean[:, cov_names.index(cov)].std(ddof=1))
        rows_theta.append(row_theta)

        row_mixing = {
            "model": name,
            "theta_0_1_acf1": acf1(theta[:, 0, 1]),
            "theta_0_1_ess": ess(theta[:, 0, 1]),
            "theta_5_0_acf1": acf1(theta[:, 5, 0]),
            "theta_5_0_ess": ess(theta[:, 5, 0]),
            "eta_0_0_acf1": acf1(eta[:, 0, 0]),
            "eta_0_0_ess": ess(eta[:, 0, 0]),
        }
        if "rho" in d.files:
            rho = d["rho"].astype(float)
            row_mixing.update(
                {
                    "rho_mean": float(rho.mean()),
                    "rho_sd": float(rho.std(ddof=1)),
                    "rho_acf1": acf1(rho),
                    "rho_ess": ess(rho),
                }
            )
        else:
            row_mixing.update({"rho_mean": np.nan, "rho_sd": np.nan, "rho_acf1": np.nan, "rho_ess": np.nan})
        if "omega_cross" in d.files:
            omega = d["omega_cross"].astype(float)
            row_mixing.update(
                {
                    "omega_mean": float(omega.mean()),
                    "omega_sd": float(omega.std(ddof=1)),
                    "omega_acf1": acf1(omega),
                    "omega_ess": ess(omega),
                }
            )
        else:
            row_mixing.update({"omega_mean": np.nan, "omega_sd": np.nan, "omega_acf1": np.nan, "omega_ess": np.nan})
        rows_mixing.append(row_mixing)

        pd.DataFrame(theta_mean, index=category_cols, columns=cov_names).to_csv(out_three / f"theta_mean_{name}.csv")

    pd.DataFrame(rows_auc).to_csv(out_three / "comparison_auc_summary.csv", index=False)
    pd.DataFrame(rows_theta).to_csv(out_three / "comparison_theta_summary.csv", index=False)
    pd.DataFrame(rows_mixing).to_csv(out_three / "comparison_mixing_summary.csv", index=False)

    # Three-way ROC
    plt.figure(figsize=(6, 5))
    for name, label, color in [
        ("gap_shrinkage", "Gap-shrinkage", "#1f77b4"),
        ("fused_lasso", "Fused lasso", "#d62728"),
        ("normal_prior", "Normal prior", "#2ca02c"),
    ]:
        plt.plot(results[name]["fpr"], results[name]["tpr"], lw=2, color=color, label=f"{label} (AUC={results[name]['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(frameon=False, loc="lower right")
    plt.tight_layout()
    plt.savefig(out_three / "roc_curve_comparison.png", dpi=200)
    plt.close()

    # Two-way ROC used in paper
    plt.figure(figsize=(6, 5))
    for name, label, color in [
        ("gap_shrinkage", "Gap-shrinkage", "#1f77b4"),
        ("fused_lasso", "Fused lasso", "#d62728"),
    ]:
        plt.plot(results[name]["fpr"], results[name]["tpr"], lw=2, color=color, label=f"{label} (AUC={results[name]['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(frameon=False, loc="lower right")
    plt.tight_layout()
    plt.savefig(out_roc / "roc_curve_comparison.png", dpi=200)
    plt.close()
    pd.DataFrame(
        [{"model": name, "auc": results[name]["auc"]} for name in ["gap_shrinkage", "fused_lasso"]]
    ).to_csv(out_roc / "auc_summary.csv", index=False)

    # Gap-only thresholded pairwise absdiff heatmaps
    gap = results["gap_shrinkage"]
    cov_names = gap["cov_names"]
    category_cols = gap["category_cols"]
    order = gap["order"]
    bounds = gap["bounds"]
    cats = [category_cols[i] for i in order]
    mats = [thresholded_absdiff(gap["theta_mean"], k, order) for k in range(len(cov_names))]
    for cov, mat in zip(cov_names, mats):
        vmax = float(mat.max()) if float(mat.max()) > 0 else 1.0
        fig, ax = plt.subplots(figsize=(9.8, 8.6))
        draw_heatmap(ax, mat, bounds, labels=cats, vmax=vmax)
        fig.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(out_gap / f"pairwise_absdiff_{cov}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(14, 12), constrained_layout=True)
    for idx, (ax, cov) in enumerate(zip(axes.ravel(), SELECTED_COVS)):
        k = cov_names.index(cov)
        mat = mats[k]
        vmax = float(mat.max()) if float(mat.max()) > 0 else 1.0
        draw_heatmap(ax, mat, bounds, labels=cats, vmax=vmax)
        ax.set_title(DISPLAY_NAMES.get(cov, cov), fontsize=14)
        if idx < 2:
            ax.set_xticklabels([])
        if idx % 2 == 1:
            ax.set_yticklabels([])
        fig.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.02)
    fig.savefig(out_gap / "pairwise_absdiff_selected_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    np.savez_compressed(out_gap / "thresholded_absdiff_matrices.npz", **{cov: mat.astype(np.float32) for cov, mat in zip(cov_names, mats)})

    # Two-way comparison heatmaps used in paper
    for cov in SELECTED_COVS:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.5), constrained_layout=True)
        mats_two = []
        for name in ["gap_shrinkage", "fused_lasso"]:
            k = results[name]["cov_names"].index(cov)
            mats_two.append(thresholded_absdiff(results[name]["theta_mean"], k, results[name]["order"]))
        vmax_two = max(float(m.max()) for m in mats_two)
        for ax, name, title, mat in zip(axes, ["gap_shrinkage", "fused_lasso"], ["Gap-shrinkage", "Fused lasso"], mats_two):
            draw_heatmap(ax, mat, results[name]["bounds"], labels=None, vmax=vmax_two)
            ax.set_title(title)
        fig.colorbar(axes[0].images[0], ax=axes.ravel().tolist(), fraction=0.03, pad=0.02)
        fig.savefig(out_two / f"compare_{cov}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    with open(out_three / "summary.txt", "w") as fh:
        fh.write(pd.DataFrame(rows_auc).to_string(index=False))
        fh.write("\n\n")
        fh.write(pd.DataFrame(rows_theta).to_string(index=False))
        fh.write("\n\n")
        fh.write(pd.DataFrame(rows_mixing).to_string(index=False))


if __name__ == "__main__":
    main()
