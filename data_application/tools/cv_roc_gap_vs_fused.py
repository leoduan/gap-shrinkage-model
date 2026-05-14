from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import KFold

import fused_lasso_probit as fusedmod
import gap_shrinkage_probit as gapmod
import normal_probit as normalmod


os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")


def subset_bundle(bundle, row_idx: np.ndarray):
    row_idx = np.asarray(row_idx, dtype=np.int64)
    old_h = bundle.h_idx[row_idx]
    uniq_h, new_h = np.unique(old_h, return_inverse=True)
    house_trip_indices = [np.flatnonzero(new_h == h) for h in range(len(uniq_h))]
    kwargs = {
        "X": bundle.X[row_idx].copy(),
        "Y": bundle.Y[row_idx].copy(),
        "h_idx": new_h.astype(np.int64),
        "category_cols": list(bundle.category_cols),
        "cov_names": list(bundle.cov_names),
        "dept_list": list(bundle.dept_list),
        "house_trip_indices": house_trip_indices,
    }
    if hasattr(bundle, "B"):
        kwargs["B"] = bundle.B.copy()
        kwargs["same_dept_edge"] = bundle.same_dept_edge.copy()
    else:
        kwargs["LambdaB"] = bundle.LambdaB.copy()
        kwargs["BtLam"] = bundle.BtLam.copy()
    return type(bundle)(**kwargs), uniq_h


def posterior_predictive_scores(npz_path: Path, test_bundle, train_households: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(npz_path, allow_pickle=True)
    theta_mean = d["theta"].mean(axis=0)
    eta_mean = np.einsum("ncq,nhq->nhc", d["W"], d["gamma"]).mean(axis=0)
    eta_default = eta_mean.mean(axis=0)

    train_map = {int(h): i for i, h in enumerate(train_households.tolist())}
    eta_test = np.empty((test_bundle.X.shape[0], theta_mean.shape[0]), dtype=np.float64)
    for i, h in enumerate(test_bundle.h_idx):
        mapped = train_map.get(int(h))
        eta_test[i] = eta_mean[mapped] if mapped is not None else eta_default

    mu = test_bundle.X @ theta_mean.T + eta_test
    p = ndtr(mu)
    return test_bundle.Y.reshape(-1), p.reshape(-1)


def run_cv_for_model(model_name: str, module, full_bundle, folds: list[tuple[np.ndarray, np.ndarray]], warmup: int, samples: int, thin: int, seed: int) -> dict:
    all_y = []
    all_score = []
    fold_aucs = []

    with TemporaryDirectory(prefix=f"cv_{model_name}_") as tmpdir:
        tmpdir = Path(tmpdir)
        for fold_id, (train_idx, test_idx) in enumerate(folds, start=1):
            train_bundle, train_households = subset_bundle(full_bundle, train_idx)
            test_bundle, _ = subset_bundle(full_bundle, test_idx)
            # preserve original household ids on test for lookup against training households
            test_bundle.h_idx = full_bundle.h_idx[test_idx].copy()

            out_path = tmpdir / f"{model_name}_fold{fold_id}.npz"
            module.run_sampler(
                bundle=train_bundle,
                warmup=warmup,
                samples=samples,
                thin=thin,
                sample_seed=seed + fold_id,
                output_path=out_path,
            )
            y_true, y_score = posterior_predictive_scores(out_path, test_bundle, train_households)
            all_y.append(y_true)
            all_score.append(y_score)
            fold_aucs.append(float(roc_auc_score(y_true, y_score)))

    y = np.concatenate(all_y)
    score = np.concatenate(all_score)
    fpr, tpr, _ = roc_curve(y, score)
    auc = float(roc_auc_score(y, score))
    return {
        "y": y,
        "score": score,
        "fpr": fpr,
        "tpr": tpr,
        "auc": auc,
        "fold_aucs": np.array(fold_aucs, dtype=np.float64),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-validated ROC comparison for gap-shrinkage, fused-lasso, and normal-prior models.")
    parser.add_argument("--sample-size", type=int, default=1000)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--thin", type=int, default=1)
    parser.add_argument("--output-dir", type=str, default="cv_roc_gap_vs_fused")
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    bundle_gap = gapmod.build_data(base, sample_size=args.sample_size, sample_seed=args.sample_seed)
    bundle_fused = fusedmod.build_data(base, sample_size=args.sample_size, sample_seed=args.sample_seed)
    bundle_normal = normalmod.build_data(base, sample_size=args.sample_size, sample_seed=args.sample_seed)

    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.sample_seed)
    folds = [(train_idx, test_idx) for train_idx, test_idx in kf.split(bundle_gap.X)]

    results = {
        "Gap-shrinkage": run_cv_for_model(
            "gap_shrinkage", gapmod, bundle_gap, folds, args.warmup, args.samples, args.thin, args.sample_seed
        ),
        "Fused lasso": run_cv_for_model(
            "fused_lasso", fusedmod, bundle_fused, folds, args.warmup, args.samples, args.thin, args.sample_seed + 100
        ),
        "Normal prior": run_cv_for_model(
            "normal_prior", normalmod, bundle_normal, folds, args.warmup, args.samples, args.thin, args.sample_seed + 200
        ),
    }

    outdir = base / args.output_dir
    outdir.mkdir(exist_ok=True)

    for name, res in results.items():
        key = name.lower().replace(" ", "_").replace("-", "_")
        np.savez_compressed(
            outdir / f"{key}_cv_roc.npz",
            fpr=res["fpr"],
            tpr=res["tpr"],
            auc=np.array(res["auc"]),
            fold_aucs=res["fold_aucs"],
            y=res["y"],
            score=res["score"],
        )

    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    colors = {"Gap-shrinkage": "#C43C39", "Fused lasso": "#2E6FBB", "Normal prior": "#2A9D55"}
    for name, res in results.items():
        ax.plot(res["fpr"], res["tpr"], lw=2.2, color=colors[name], label=f"{name} (AUC={res['auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="black", lw=1, ls="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{args.folds}-fold Cross-validated ROC")
    ax.legend(frameon=False, loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(outdir / "cv_roc_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    with open(outdir / "cv_auc_summary.txt", "w") as f:
        f.write(
            f"Configuration: folds={args.folds}, warmup={args.warmup}, samples={args.samples}, thin={args.thin}, sample_size={args.sample_size}\n"
        )
        for name, res in results.items():
            fold_str = ", ".join(f"{x:.6f}" for x in res["fold_aucs"])
            f.write(f"{name}: pooled_AUC={res['auc']:.6f}; fold_AUCs=[{fold_str}]\n")

    print(outdir)
    for name, res in results.items():
        print(f"{name}: pooled AUC={res['auc']:.6f}; fold AUCs={res['fold_aucs']}")


if __name__ == "__main__":
    main()
