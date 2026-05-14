#!/usr/bin/env python
"""
Experiment 3 — KL / Bregman Projection to Monotone Simplex.
Run with:  mamba run -n leo python exp3_bregman_monotone.py
"""

from jax import config
config.update("jax_enable_x64", True)

import itertools
import jax
import jax.numpy as jnp
import jax.nn as jnn
import numpy as np
import numpyro
import numpyro.distributions as dist
import numpyro.infer as infer
import arviz as az

from utils import run_nuts, save_run

# ---------------------------------------------------------------------------
# Experiment grid
# ---------------------------------------------------------------------------
P        = 10
NS       = [50, 200]
ALPHAS   = [1000, 5000, "n"]
N_REPS   = 50
N_WARMUP = 1000
N_SAMP   = 1000


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def make_data(p, n, seed):
    rng = np.random.default_rng(seed)
    raw = rng.dirichlet(np.ones(p))
    theta0 = np.sort(raw)           # monotone increasing probability vector
    counts = rng.multinomial(n, theta0)
    return jnp.array(counts, dtype=jnp.float64), theta0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sorted_simplex(v):
    """
    Map unconstrained v in R^p -> sorted probability vector on Delta^{p-1}.

    Let d_k = softplus(v_k) be positive increments (differences of theta).
    We need sum_j theta_j = 1, where theta_j = sum_{k<=j} d_k.
    Since sum_j theta_j = sum_k (p-k) * d_k, we normalise by dot([p,...,1], d).
    """
    d = jnn.softplus(v)
    p = d.shape[0]
    weights = jnp.arange(p, 0, -1, dtype=d.dtype)   # [p, p-1, ..., 1]
    norm = jnp.dot(weights, d)
    d = d / norm
    return jnp.cumsum(d)   # monotone, sums to... let's verify below


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def model_gap_shrink_kl(counts, n_obs, alpha):
    """
    Gap-shrinkage prior for KL Bregman projection onto monotone simplex.

    beta in Delta^{p-1}  (no monotone constraint — ambient variable)
    theta in C_0 ∩ Delta^{p-1}  (monotone, via sorted_simplex)
    u in U = {u: partial sums >= 0, sum = 0}  (via lam differences)

    Gap = KL(theta || beta) + log(sum_j beta_j * exp(-u_j))

    n_obs must be a static Python int (not a JAX tracer).
    """
    p = counts.shape[0]

    # beta: unconstrained -> softmax -> Delta^{p-1}
    b_raw = numpyro.sample("b_raw", dist.Normal(jnp.zeros(p), jnp.ones(p)))
    beta = jnn.softmax(b_raw)

    # theta: unconstrained p-vector -> sorted simplex
    t_raw = numpyro.sample("t_raw", dist.Normal(jnp.zeros(p), jnp.ones(p)))
    theta = sorted_simplex(t_raw)

    # u: u_j = lam_j - lam_{j-1}  (differences of non-neg lam, with lam_0=lam_p=0)
    # sum_{j=1}^k u_j = lam_k >= 0  ✓  and sum_all = lam_p - lam_0 = 0  ✓
    lam_inner = numpyro.sample("lam_inner", dist.HalfNormal(jnp.ones(p - 1)))
    lam = jnp.concatenate([jnp.array([0.0]), lam_inner, jnp.array([0.0])])
    u = jnp.diff(lam)   # u_j = lam_j - lam_{j-1}, length p

    # KL gap = KL(theta || beta) + log(sum_j beta_j exp(-u_j))
    kl_term  = jnp.sum(theta * jnp.log((theta + 1e-15) / (beta + 1e-15)))
    log_term = jnp.log(jnp.dot(beta, jnp.exp(-u)) + 1e-15)
    gap = kl_term + log_term
    numpyro.factor("gap_penalty", -alpha * gap)

    numpyro.sample("counts", dist.Multinomial(total_count=n_obs, probs=theta), obs=counts)


def isotonic_l2_jax(y, n_passes=30):
    """
    L2 isotonic regression (non-decreasing) via repeated adjacent-pair averaging.
    Uses jax.lax.scan for JAX-compatibility.
    """
    p = y.shape[0]

    def one_pass(y, _):
        def fwd(y, i):
            merge = y[i] > y[i + 1]
            avg = (y[i] + y[i + 1]) / 2.0
            y = jnp.where(merge, y.at[i].set(avg).at[i + 1].set(avg), y)
            return y, None
        y, _ = jax.lax.scan(fwd, y, jnp.arange(p - 1))
        return y, None

    y_final, _ = jax.lax.scan(one_pass, y, None, length=n_passes)
    return y_final


def kl_proj_monotone_simplex(beta, n_iter=30):
    """
    KL projection of beta onto monotone simplex.

    Minimises KL(theta || beta) s.t. theta in Delta^{p-1} and theta non-decreasing.
    Solution: L2 isotonic regression on log(beta), then exp + renormalise.
    (Within each isotonic block z_j ∝ beta_j, so log z_j = log beta_j + const.)
    """
    log_beta = jnp.log(beta + 1e-15)
    log_theta = isotonic_l2_jax(log_beta, n_passes=n_iter)
    theta = jnp.exp(log_theta)
    return theta / theta.sum()


def model_exact_kl_proj(counts, n_obs, n_iter=30):
    """
    Exact KL projection baseline: sample beta on Delta^{p-1} freely,
    map theta = T(beta) = KL projection onto monotone simplex via isotonic regression,
    use theta in likelihood.  No gap penalty — this is the comparison method.
    """
    p = counts.shape[0]
    b_raw = numpyro.sample("b_raw", dist.Normal(jnp.zeros(p), jnp.ones(p)))
    beta = jnn.softmax(b_raw)
    theta = kl_proj_monotone_simplex(beta, n_iter=n_iter)
    numpyro.sample("counts", dist.Multinomial(total_count=n_obs, probs=theta), obs=counts)


# ---------------------------------------------------------------------------
# Per-replicate runner
# ---------------------------------------------------------------------------
def run_one(n, rep, method, alpha_spec):
    data_seed = 3000 * rep
    run_seed  = 3000 * rep + 1

    counts, theta0 = make_data(P, n, data_seed)
    alpha = n if alpha_spec == "n" else alpha_spec
    alpha_tag = "n" if alpha_spec == "n" else (str(alpha_spec) if alpha_spec is not None else "na")

    n_obs = int(counts.sum())   # static int, safe to use as Multinomial total_count

    if method == "gap-shrink-kl":
        model_fn = model_gap_shrink_kl
        kwargs = dict(counts=counts, n_obs=n_obs, alpha=float(alpha))
    elif method == "exact-kl-proj":
        model_fn = model_exact_kl_proj
        kwargs = dict(counts=counts, n_obs=n_obs)
        alpha_tag = "na"
    else:
        raise ValueError(f"Unknown method: {method}")

    idata, elapsed = run_nuts(
        model_fn, kwargs,
        num_warmup=N_WARMUP, num_samples=N_SAMP,
        seed=run_seed,
    )

    filename = f"rep{rep:03d}_n{n}_method{method}_alpha{alpha_tag}.nc"
    save_run(
        idata, "exp3", filename,
        rep=rep, n=n,
        method=method, alpha=alpha_tag,
        theta0=theta0.tolist(),
        elapsed_sec=elapsed, seed=run_seed,
    )
    print(f"[exp3] saved {filename}  ({elapsed:.1f}s)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    settings = list(itertools.product(NS, range(N_REPS)))

    for n, rep in settings:
        for alpha_spec in ALPHAS:
            run_one(n, rep, "gap-shrink-kl", alpha_spec)
        run_one(n, rep, "exact-kl-proj", None)
