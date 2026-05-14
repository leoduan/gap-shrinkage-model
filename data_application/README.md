This directory contains a self-contained export of the data-application code without the real panel data.

Files

- `synthetic_panel.py`
  Builds a synthetic panel with the same dimensions and department graph used in the paper.
- `prepare_synthetic_data.py`
  Writes the default synthetic dataset to `synthetic_data/synthetic_panel_data.npz`.
- `gap_shrinkage_probit.py`
  Gap-shrinkage probit sampler on the synthetic dataset.
- `fused_lasso_probit.py`
  Bayesian fused-lasso probit sampler on the synthetic dataset.
- `normal_probit.py`
  Independent-Gaussian-prior probit baseline on the synthetic dataset.
- `tools/`
  Copied plotting and comparison utilities from the original project tree. These are included for reference and further cleanup, but some still assume result files from the original workflow.

Quick start

Generate the synthetic dataset:

```bash
python3 prepare_synthetic_data.py
```

Run the three samplers:

```bash
python3 gap_shrinkage_probit.py --warmup 100 --samples 100 --thin 1
python3 fused_lasso_probit.py --warmup 100 --samples 100 --thin 1
python3 normal_probit.py --warmup 100 --samples 100 --thin 1
```

The default synthetic dataset matches the application dimensions used in the manuscript:

- `803` trips
- `26` product subcategories
- `793` households
- `9` covariates

The category taxonomy and department structure follow the same six-block graph used in the paper, but all observations are simulated.
