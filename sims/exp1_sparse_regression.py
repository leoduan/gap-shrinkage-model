#!/usr/bin/env python
"""
Experiment 1 — Sparse Regression via l1 Proximal Prior.
Run with:  mamba run -n leo python exp1_sparse_regression.py
"""

from jax import config
config.update("jax_enable_x64", True)

import itertools
import jax
import jax.numpy as jnp
import jax.random as random
import numpy as np
import numpyro
import numpyro.distributions as dist
import numpyro.infer as infer
import arviz as az

from utils import run_nuts, save_run

# ---------------------------------------------------------------------------
# Experiment grid
# ---------------------------------------------------------------------------
NS       = [200]
PS       = [500]
ALPHAS   = [1000]
N_REPS   = 20
N_WARMUP = 1000
N_SAMP   = 1000
S_TRUE   = 5                # number of nonzero entries


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def make_data(n, p, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    nz = rng.choice(p, size=S_TRUE, replace=False)
    theta0 = np.zeros(p)
    theta0[nz] = rng.choice([-4, -2, 2, 4], size=S_TRUE)
    Y = X @ theta0 + rng.standard_normal(n)
    return jnp.array(X), jnp.array(Y), theta0


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def _gap_shrink_core(X, Y, alpha, with_log_lam):
    """
    Gap-shrinkage prior from the paper:
      Pi_0(theta, u | lam) ∝
        exp{ -alpha * sum_j (lam - |u_j|) * |theta_j| }
        * 1(||u||_inf <= lam)
        * prod_j (1 + (theta_j + u_j)^2 / sigma^2)^{-1}

    Parameterize u_j = lam * u_raw_j with u_raw_j ~ Uniform(-1, 1),
    so (lam - |u_j|) = lam * (1 - |u_raw_j|) and the penalty becomes
    -alpha * lam * sum_j (1 - |u_raw_j|) * |theta_j|.
    """
    n, p = X.shape
    sigma   = numpyro.sample("sigma",   dist.HalfNormal(1.0))
    lam_raw = numpyro.sample("lam_raw", dist.Gamma(2.0, 1.0))
    lam     = sigma * lam_raw
    theta = numpyro.sample("theta", dist.ImproperUniform(
                dist.constraints.real, batch_shape=(p,), event_shape=()))
    u_raw = numpyro.sample("u_raw", dist.Uniform(-1.0, 1.0).expand([p]))
    u     = lam * u_raw
    numpyro.factor("beta_prior", dist.Cauchy(0., sigma).log_prob(theta + u).sum())
    # Paper gap: sum_j (lam - |u_j|) * |theta_j| = lam * sum_j (1 - |u_raw_j|) * |theta_j|
    gap = jnp.sum((1.0 - jnp.abs(u_raw)) * jnp.abs(theta))
    penalty = -alpha * lam * gap + (p * jnp.log(lam) if with_log_lam else 0.0)
    numpyro.factor("gap_penalty", penalty)
    numpyro.sample("Y", dist.Normal(X @ theta, sigma), obs=Y)


def model_gap_shrink(X, Y, alpha):
    """Gap-shrinkage (paper formula) without + p*log(lam) term."""
    _gap_shrink_core(X, Y, alpha, with_log_lam=False)


def model_gap_shrink_log(X, Y, alpha):
    """Gap-shrinkage (paper formula) with + p*log(lam) term."""
    _gap_shrink_core(X, Y, alpha, with_log_lam=True)



def model_l1proximal(X, Y):
    """
    Exact l1-ball prior via element-wise soft-thresholding (Xu et al. 2023).
    theta = sign(beta) * (|beta| - lam)_+   (proximal operator of lam*||.||_1)
    """
    n, p = X.shape
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    lam   = numpyro.sample("lam",   dist.Gamma(1.0, 1.0))
    beta  = numpyro.sample("beta",  dist.Cauchy(jnp.zeros(p), jnp.ones(p)))
    theta = jnp.sign(beta) * jnp.maximum(jnp.abs(beta) - lam, 0.0)
    numpyro.sample("Y", dist.Normal(X @ theta, sigma), obs=Y)


def project_l1ball(v, radius):
    """Project v onto {x : ||x||_1 <= radius} (Duchi et al. 2008)."""
    abs_v = jnp.abs(v)
    n = v.shape[0]
    u = jnp.sort(abs_v)[::-1]
    cssv = jnp.cumsum(u)
    ind = jnp.arange(1, n + 1, dtype=jnp.float64)
    rho = jnp.sum(u > (cssv - radius) / ind)
    # differentiable gather via one_hot
    theta = jnp.maximum(0.0, (jnp.dot(jax.nn.one_hot(rho - 1, n, dtype=jnp.float64), cssv) - radius) / rho)
    return jnp.sign(v) * jnp.maximum(abs_v - theta, 0.0)


def model_l1ball(X, Y):
    """
    Exact l1-ball prior via projection (Duchi et al. 2008).
    theta = P_{||.||_1 <= radius}(beta)
    Priors match the Stan reference: beta ~ Normal(0, 10), sigma ~ Exponential(1), radius ~ HalfCauchy(1).
    """
    n, p = X.shape
    sigma  = numpyro.sample("sigma",  dist.Exponential(1.0))
    radius = numpyro.sample("radius", dist.HalfCauchy(1.0))
    beta   = numpyro.sample("beta",   dist.Normal(jnp.zeros(p), 10.0 * jnp.ones(p)))
    theta  = project_l1ball(beta, radius)
    numpyro.sample("Y", dist.Normal(X @ theta, sigma), obs=Y)


def model_horseshoe(X, Y):
    n, p = X.shape
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    tau   = numpyro.sample("tau",   dist.HalfCauchy(1.0))
    lam   = numpyro.sample("lam",   dist.HalfCauchy(jnp.ones(p)))
    theta = numpyro.sample("theta", dist.Normal(0.0, sigma * tau * lam))
    numpyro.sample("Y", dist.Normal(X @ theta, sigma), obs=Y)


def model_bayes_lasso(X, Y):
    n, p = X.shape
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    lam   = numpyro.sample("lam",   dist.Gamma(1.0, 1.0))
    theta = numpyro.sample("theta", dist.Laplace(jnp.zeros(p), sigma / lam))
    numpyro.sample("Y", dist.Normal(X @ theta, sigma), obs=Y)


def model_gdp(X, Y):
    """
    Generalized Double Pareto prior (Armagan et al. 2013).
    theta_j | xi_j ~ Laplace(0, sigma * xi_j)
    xi_j ~ Gamma(alpha_gdp + 1, eta)
    Marginal: p(theta_j) ∝ (1 + |theta_j| / (alpha_gdp * eta))^{-(alpha_gdp + 1)}
    """
    n, p = X.shape
    sigma      = numpyro.sample("sigma",      dist.HalfNormal(1.0))
    alpha_gdp  = 1.0
    eta        = numpyro.sample("eta",        dist.Gamma(1.0, 1.0))
    xi         = numpyro.sample("xi",         dist.Gamma(alpha_gdp + 1, eta).expand([p]))
    theta      = numpyro.sample("theta",      dist.Laplace(jnp.zeros(p), sigma * xi))
    numpyro.sample("Y", dist.Normal(X @ theta, sigma), obs=Y)


def model_gdp_marginal(X, Y):
    """
    Generalized Double Pareto prior in direct marginal form (Armagan et al. 2013).
    p(theta_j | alpha, c) = alpha/(2*c) * (1 + |theta_j|/c)^{-(alpha+1)},  c = sigma * eta
    No auxiliary variables — log-density added via numpyro.factor.
    """
    n, p = X.shape
    sigma     = numpyro.sample("sigma",     dist.HalfNormal(1.0))
    alpha_gdp = 1.0
    eta       = numpyro.sample("eta",       dist.Gamma(1.0, 1.0))
    theta     = numpyro.sample("theta",     dist.ImproperUniform(
                    dist.constraints.real, batch_shape=(p,), event_shape=()))
    c = sigma * eta
    log_prior = (p * (jnp.log(alpha_gdp) - jnp.log(2.0) - jnp.log(c))
                 - (alpha_gdp + 1.0) * jnp.sum(jnp.log(1.0 + jnp.abs(theta) / c)))
    numpyro.factor("gdp_prior", log_prior)
    numpyro.sample("Y", dist.Normal(X @ theta, sigma), obs=Y)


# ---------------------------------------------------------------------------
# Per-replicate runner
# ---------------------------------------------------------------------------
def run_one(n, p, rep, method, alpha_spec):
    data_seed = 1000 * rep
    run_seed  = 1000 * rep + 1

    X, Y, theta0 = make_data(n, p, data_seed)
    alpha = n if alpha_spec == "n" else alpha_spec
    alpha_tag = "n" if alpha_spec == "n" else str(alpha_spec)

    if method == "gap-shrink":
        model_fn = model_gap_shrink
        kwargs = dict(X=X, Y=Y, alpha=float(alpha))
    elif method == "gap-shrink-log":
        model_fn = model_gap_shrink_log
        kwargs = dict(X=X, Y=Y, alpha=float(alpha))
    elif method == "horseshoe":
        model_fn = model_horseshoe
        kwargs = dict(X=X, Y=Y)
        alpha_tag = "na"
    elif method == "bayes-lasso":
        model_fn = model_bayes_lasso
        kwargs = dict(X=X, Y=Y)
        alpha_tag = "na"
    elif method == "l1proximal":
        model_fn = model_l1proximal
        kwargs = dict(X=X, Y=Y)
        alpha_tag = "na"
    elif method == "l1ball":
        model_fn = model_l1ball
        kwargs = dict(X=X, Y=Y)
        alpha_tag = "na"
    elif method == "gdp":
        model_fn = model_gdp
        kwargs = dict(X=X, Y=Y)
        alpha_tag = "na"
    elif method == "gdp-marginal":
        model_fn = model_gdp_marginal
        kwargs = dict(X=X, Y=Y)
        alpha_tag = "na"
    else:
        raise ValueError(f"Unknown method: {method}")

    idata, elapsed = run_nuts(
        model_fn, kwargs,
        num_warmup=N_WARMUP, num_samples=N_SAMP,
        seed=run_seed,
    )

    filename = f"rep{rep:03d}_n{n}_p{p}_method{method}_alpha{alpha_tag}.nc"
    save_run(
        idata, "exp1", filename,
        rep=rep, n=n, p=p,
        method=method, alpha=alpha_tag,
        theta0=theta0.tolist(),
        elapsed_sec=elapsed,
        seed=run_seed,
    )
    print(f"[exp1] saved {filename}  ({elapsed:.1f}s)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)

    tasks = []
    for n, p, rep in itertools.product(NS, PS, range(N_REPS)):
        for alpha_spec in ALPHAS:
            tasks.append((n, p, rep, "gap-shrink",     alpha_spec))
            tasks.append((n, p, rep, "gap-shrink-log", alpha_spec))
        for method in ["horseshoe", "bayes-lasso", "l1proximal", "l1ball", "gdp", "gdp-marginal"]:

            tasks.append((n, p, rep, method, None))

    n_workers = max(1, mp.cpu_count() - 1)
    print(f"Running {len(tasks)} tasks on {n_workers} workers...")
    with mp.Pool(n_workers) as pool:
        pool.starmap(run_one, tasks)
