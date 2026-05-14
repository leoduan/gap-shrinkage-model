"""Shared utilities for all simulation experiments."""

from jax import config
config.update("jax_enable_x64", True)

import os
import time
import jax.numpy as jnp
import arviz as az


RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def results_path(exp: str, filename: str) -> str:
    folder = os.path.join(RESULTS_DIR, exp)
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, filename)


def save_run(idata: az.InferenceData, exp: str, filename: str, **meta):
    """Attach metadata and save InferenceData as NetCDF4."""
    idata.attrs.update(meta)
    path = results_path(exp, filename)
    idata.to_netcdf(path)
    return path


def run_nuts(model, model_kwargs: dict, num_warmup=1000, num_samples=1000,
             thinning=1, seed=0):
    """Run 1 NUTS chain; return (InferenceData, elapsed_seconds).

    With thinning > 1, runs num_samples * thinning sampling iterations and
    keeps every thinning-th draw, yielding num_samples in the output.
    """
    import numpyro
    import numpyro.infer as infer
    from jax import random

    numpyro.set_host_device_count(1)
    kernel = infer.NUTS(model)
    mcmc = infer.MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        thinning=thinning,
        num_chains=1,
        progress_bar=False,
    )
    rng = random.PRNGKey(seed)
    t0 = time.perf_counter()
    mcmc.run(rng, **model_kwargs)
    elapsed = time.perf_counter() - t0
    idata = az.from_numpyro(mcmc)
    return idata, elapsed


def run_barker(model, model_kwargs: dict, num_warmup=1000, num_samples=1000,
               thinning=1, target_accept_prob=0.6, seed=0):
    """Run 1 BarkerMH chain; return (InferenceData, elapsed_seconds)."""
    import numpyro
    import numpyro.infer as infer
    from jax import random

    numpyro.set_host_device_count(1)
    kernel = infer.BarkerMH(model, target_accept_prob=target_accept_prob,
                            dense_mass=True)
    mcmc = infer.MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        thinning=thinning,
        num_chains=1,
        progress_bar=False,
    )
    rng = random.PRNGKey(seed)
    t0 = time.perf_counter()
    mcmc.run(rng, **model_kwargs)
    elapsed = time.perf_counter() - t0
    idata = az.from_numpyro(mcmc)
    return idata, elapsed
