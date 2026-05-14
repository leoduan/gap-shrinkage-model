#!/usr/bin/env python
"""
Experiment 5 — Sensitivity to alpha (sparse regression, n=200, p=50).
Run with:  mamba run -n leo python exp5_alpha_sensitivity.py
"""

from jax import config
config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import numpyro.infer as infer
import arviz as az

from utils import run_nuts, save_run
from exp1_sparse_regression import make_data, model_gap_shrink

# ---------------------------------------------------------------------------
# Experiment grid
# ---------------------------------------------------------------------------
N        = 200
P        = 50
S_TRUE   = 5
ALPHAS   = [1, 5, 10, 50, 100, 500, N, 5 * N]
N_REPS   = 50
N_WARMUP = 1000
N_SAMP   = 1000


# ---------------------------------------------------------------------------
# Per-replicate runner
# ---------------------------------------------------------------------------
def run_one(rep, alpha):
    data_seed = 5000 * rep
    run_seed  = 5000 * rep + 1
    alpha_tag = str(int(alpha))

    X, Y, theta0 = make_data(N, P, data_seed)

    idata, elapsed = run_nuts(
        model_gap_shrink,
        dict(X=X, Y=Y, alpha=float(alpha)),
        num_warmup=N_WARMUP, num_samples=N_SAMP,
        seed=run_seed,
    )

    filename = f"rep{rep:03d}_alpha{alpha_tag}.nc"
    save_run(
        idata, "exp5", filename,
        rep=rep, n=N, p=P,
        alpha=alpha_tag, method="gap-shrink",
        theta0=theta0.tolist(),
        elapsed_sec=elapsed, seed=run_seed,
    )
    print(f"[exp5] saved {filename}  ({elapsed:.1f}s)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    for rep in range(N_REPS):
        for alpha in ALPHAS:
            run_one(rep, alpha)
