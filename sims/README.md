This directory contains the simulation code only.

Included:

- simulation drivers such as `exp1_sparse_regression.py`, `exp2_group_sparsity.py`, `exp3_bregman_monotone.py`, and related scripts
- helper modules such as `utils.py`
- plotting scripts
- the Stan program `l1ball.stan`
- the high-level experiment note `sim_spec.md`

Excluded on purpose:

- cached results under `results/`
- logs under `logs/`
- generated figures under `plots/`
- notebooks and temporary artifacts outside the core runnable code

Most scripts are copied directly from the original `sims/` directory so they retain the same relative imports.
