#!/usr/bin/env python
"""
Experiment 2 — Intersection of Convex Sets (Group Sparsity).
Run with:  mamba run -n leo python exp2_group_sparsity.py
"""

from jax import config
config.update("jax_enable_x64", True)

import itertools
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import numpyro.infer as infer
import arviz as az

from utils import run_nuts, run_barker, save_run

# ---------------------------------------------------------------------------
# Experiment grid
# ---------------------------------------------------------------------------
P         = 60          # 3 groups of 20
N_GROUPS  = 3
GROUP_SZ  = P // N_GROUPS
NS        = [300]
ALPHAS    = [1000]
N_REPS    = 20
N_WARMUP  = 1000
N_SAMP    = 1000

GROUPS = [list(range(g * GROUP_SZ, (g + 1) * GROUP_SZ)) for g in range(N_GROUPS)]


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def make_data(n, seed):
    rng = np.random.default_rng(seed)
    active_group = rng.integers(N_GROUPS)
    theta0 = np.zeros(P)
    theta0[GROUPS[active_group]] = rng.standard_normal(GROUP_SZ)
    X = rng.standard_normal((n, P))
    Y = X @ theta0 + rng.standard_normal(n)
    return jnp.array(X), jnp.array(Y), theta0, active_group


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def model_gap_shrink_group(X, Y, alpha):
    """
    Gap-shrinkage prior for intersection of J l2 balls C_j = {z: ||z_{G_j}||_2 <= lam}.

    Mirrors exp1: free parameter beta ~ Cauchy, u_j constrained to dual ball
    (||u_j||_2 <= lam) via tanh reparametrisation, theta = beta - u_full.

      sigma2 ~ InvGamma(0.1, 0.1),  sigma = sqrt(sigma2)
      lam    ~ Gamma(1.0, 1.0)
      beta   ~ Cauchy(0, I_p)
      u_raw_j ~ Normal(0, I_{sz}),  u_j = lam * tanh(||u_raw_j||) / ||u_raw_j|| * u_raw_j
      theta  = beta - u_full
      gap    = sum_j { lam * ||theta_{G_j}||_2 - u_j^T theta_{G_j} }  (>= 0 by Cauchy-Schwarz)
      Y      ~ N(X theta, sigma)

    Proximal operator: theta_j = (1 - lam/||beta_j||)_+ * beta_j  (group soft-threshold)
    Moreau decomposition: u_j = beta_j - theta_j in l2 ball of radius lam.
    """
    n, p = X.shape
    sigma  = numpyro.sample("sigma", dist.HalfNormal(1.0))
    lam    = numpyro.sample("lam", dist.Gamma(1.0, 1.0))
    beta   = numpyro.sample("beta", dist.Cauchy(jnp.zeros(p), jnp.ones(p)))

    # u_j in l2 ball of radius lam (dual of prox of lam*||.||_2) via tanh reparametrisation
    u_parts = []
    for j, grp in enumerate(GROUPS):
        sz      = len(grp)
        u_raw_j = numpyro.sample(f"u_raw_{j}", dist.Normal(jnp.zeros(sz), jnp.ones(sz)))
        norm_u  = jnp.linalg.norm(u_raw_j) + 1e-10
        u_j     = lam * jnp.tanh(norm_u) / norm_u * u_raw_j
        u_parts.append(u_j)

    u_full = jnp.concatenate(u_parts)   # groups are contiguous
    theta  = beta - u_full

    # gap = sum_j { lam * ||theta_j||_2 - u_j^T theta_j }
    gap = sum(
        lam * jnp.linalg.norm(theta[j * GROUP_SZ:(j + 1) * GROUP_SZ])
        - jnp.dot(u_parts[j], theta[j * GROUP_SZ:(j + 1) * GROUP_SZ])
        for j in range(N_GROUPS)
    )
    numpyro.factor("gap_penalty", -alpha * gap + p * jnp.log(lam))
    numpyro.sample("Y", dist.Normal(X @ theta, sigma), obs=Y)


def model_exact_group_proj(X, Y):
    """
    Exact projected prior using group soft-threshold (proximal of lam * ||.||_2).
    Same hyperprior as gap-shrink; theta = prox_{lam ||.||_2}(beta) per group.
    Closed-form per group (groups disjoint):
      theta_{G_j} = (1 - lam / ||beta_{G_j}||_2)_+ * beta_{G_j}
    """
    n, p = X.shape
    sigma  = numpyro.sample("sigma", dist.HalfNormal(1.0))
    lam    = numpyro.sample("lam", dist.Gamma(1.0, 1.0))
    beta   = numpyro.sample("beta", dist.Cauchy(jnp.zeros(p), jnp.ones(p)))

    theta_parts = []
    for j in range(N_GROUPS):
        beta_j = beta[j * GROUP_SZ:(j + 1) * GROUP_SZ]
        norm_j = jnp.linalg.norm(beta_j) + 1e-10
        theta_j = jnp.maximum(1.0 - lam / norm_j, 0.0) * beta_j
        theta_parts.append(theta_j)
    theta = jnp.concatenate(theta_parts)
    numpyro.sample("Y", dist.Normal(X @ theta, sigma), obs=Y)


def model_group_horseshoe(X, Y):
    """Group horseshoe: shared half-Cauchy scale per group."""
    n, p = X.shape
    tau = numpyro.sample("tau", dist.HalfCauchy(1.0))
    theta_list = []
    for j, grp in enumerate(GROUPS):
        sz = len(grp)
        tau_j = numpyro.sample(f"tau_{j}", dist.HalfCauchy(1.0))
        theta_j = numpyro.sample(f"theta_{j}", dist.Normal(jnp.zeros(sz), tau * tau_j))
        theta_list.append(theta_j)
    theta = jnp.concatenate(theta_list)
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    numpyro.sample("Y", dist.Normal(X @ theta, sigma), obs=Y)


def model_group_lasso(X, Y):
    """Bayesian group LASSO: Laplace-like prior on group norms."""
    n, p = X.shape
    lam = numpyro.sample("lam", dist.HalfCauchy(1.0))
    theta_list = []
    for j, grp in enumerate(GROUPS):
        sz = len(grp)
        theta_j = numpyro.sample(f"theta_{j}", dist.Normal(jnp.zeros(sz), jnp.ones(sz)))
        theta_list.append(theta_j)
        norms_j = jnp.sqrt(jnp.sum(theta_j ** 2) + 1e-15)
        numpyro.factor(f"group_lasso_{j}", -lam * norms_j)
    theta = jnp.concatenate(theta_list)
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    numpyro.sample("Y", dist.Normal(X @ theta, sigma), obs=Y)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Initial mass matrix for gap-shrink-group
# ---------------------------------------------------------------------------
def _gap_shrink_init_inv_mass(X, Y, alpha, seed):
    """
    Compute initial inverse mass matrix for the (beta, u_raw_0, u_raw_1, u_raw_2)
    block following the paper's D + alpha*H_gap recipe.

    D in the paper is the curvature from the base potential (likelihood + priors);
    alpha*H_gap is the additional curvature from the gap penalty.  Together they
    equal the full Hessian of the log-joint w.r.t. (beta, u_raw), evaluated at
    the MAP.  We compute this via JAX autodiff so the correct coupling structure
    (including the tanh-reparam Jacobian) is captured automatically.

    Steps
    -----
    1. MAP via SVI (AutoDelta) – fixes lam_mode, sigma2_mode.
    2. Define log_joint(beta_u_flat | lam_mode, sigma2_mode) for the 120-d block.
    3. Compute M = -Hessian(log_joint) at MAP  (should be PD at a local maximum).
    4. Clamp tiny eigenvalues to ensure strict PD, then invert.
    """
    import numpyro
    from numpyro.infer import SVI, Trace_ELBO
    from numpyro.infer.autoguide import AutoDelta
    from jax import random, hessian as jhessian

    # -- MAP via SVI -------------------------------------------------
    guide = AutoDelta(model_gap_shrink_group)
    svi   = SVI(model_gap_shrink_group, guide,
                numpyro.optim.Adam(0.01), loss=Trace_ELBO())
    res   = svi.run(random.PRNGKey(seed), 3000,
                    X=X, Y=Y, alpha=float(alpha), progress_bar=False)
    p = res.params

    beta_mode   = p["beta_auto_loc"]
    lam_mode    = float(p["lam_auto_loc"])
    sigma2_mode = float(p["sigma2_auto_loc"])
    u_raw_modes = [p[f"u_raw_{j}_auto_loc"] for j in range(N_GROUPS)]

    # -- log joint for the 120-d (beta, u_raw) block -----------------
    def log_joint(bu_flat):
        beta   = bu_flat[:P]
        u_raws = [bu_flat[P + j * GROUP_SZ: P + (j + 1) * GROUP_SZ]
                  for j in range(N_GROUPS)]

        # Cauchy prior on beta
        lp = jnp.sum(-jnp.log1p(beta ** 2))
        # Normal prior on u_raw_j
        for ur in u_raws:
            lp -= 0.5 * jnp.sum(ur ** 2)

        # u_j, theta via tanh reparam
        u_parts = []
        for ur in u_raws:
            nr = jnp.linalg.norm(ur) + 1e-10
            u_parts.append(lam_mode * jnp.tanh(nr) / nr * ur)
        u_full = jnp.concatenate(u_parts)
        theta  = beta - u_full

        # gap penalty (paper's D + alpha*H_gap comes from this)
        gap = sum(
            lam_mode * jnp.linalg.norm(theta[j * GROUP_SZ:(j + 1) * GROUP_SZ])
            - jnp.dot(u_parts[j], theta[j * GROUP_SZ:(j + 1) * GROUP_SZ])
            for j in range(N_GROUPS)
        )
        lp += -alpha * gap + P * jnp.log(lam_mode)

        # Gaussian likelihood
        lp += jnp.sum(-((Y - X @ theta) ** 2) / (2.0 * sigma2_mode))
        return lp

    x0 = jnp.concatenate([beta_mode] + u_raw_modes)   # (120,)

    # -- M = -H (positive definite at a well-defined MAP) ------------
    H   = jhessian(log_joint)(x0)          # (120, 120)
    M   = -(H + H.T) / 2.0                # symmetrise; flip sign

    # Clamp eigenvalues to ensure strict PD
    eigvals, eigvecs = jnp.linalg.eigh(M)
    eigvals = jnp.maximum(eigvals, 1e-3)
    M = eigvecs @ jnp.diag(eigvals) @ eigvecs.T

    return jnp.linalg.inv(M)


# ---------------------------------------------------------------------------
# Per-replicate runner
# ---------------------------------------------------------------------------
def run_one(n, rep, method, alpha_spec):
    data_seed = 2000 * rep
    run_seed  = 2000 * rep + 1

    X, Y, theta0, active_group = make_data(n, data_seed)
    alpha_tag = str(alpha_spec) if alpha_spec is not None else "na"

    if method == "gap-shrink-group":
        model_fn  = model_gap_shrink_group
        kwargs    = dict(X=X, Y=Y, alpha=float(alpha_spec))
        sampler   = run_nuts
    elif method == "group-horseshoe":
        model_fn = model_group_horseshoe
        kwargs   = dict(X=X, Y=Y)
        alpha_tag = "na"
        sampler  = run_nuts
    elif method == "group-lasso-bayes":
        model_fn = model_group_lasso
        kwargs   = dict(X=X, Y=Y)
        alpha_tag = "na"
        sampler  = run_nuts
    elif method == "exact-group-proj":
        model_fn = model_exact_group_proj
        kwargs   = dict(X=X, Y=Y)
        alpha_tag = "na"
        sampler  = run_nuts
    else:
        raise ValueError(f"Unknown method: {method}")

    if sampler is run_barker:
        # BarkerMH: 50000 sampling iterations, thin by 50 → N_SAMP final draws
        idata, elapsed = sampler(
            model_fn, kwargs,
            num_warmup=N_WARMUP, num_samples=N_SAMP * 50,
            thinning=50, target_accept_prob=0.6, seed=run_seed,
        )
    else:
        # NUTS: standard 1000 warmup + 1000 samples, no thinning
        idata, elapsed = sampler(
            model_fn, kwargs,
            num_warmup=N_WARMUP, num_samples=N_SAMP,
            seed=run_seed,
        )

    filename = f"rep{rep:03d}_n{n}_method{method}_alpha{alpha_tag}.nc"
    save_run(
        idata, "exp2", filename,
        rep=rep, n=n,
        method=method, alpha=alpha_tag,
        theta0=theta0.tolist(),
        active_group=int(active_group),
        elapsed_sec=elapsed, seed=run_seed,
    )
    print(f"[exp2] saved {filename}  ({elapsed:.1f}s)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method("spawn", force=True)

    tasks = []
    for n, rep in itertools.product(NS, range(N_REPS)):
        for alpha_spec in ALPHAS:
            tasks.append((n, rep, "gap-shrink-group", alpha_spec))
        for method in ["exact-group-proj", "group-horseshoe", "group-lasso-bayes"]:
            tasks.append((n, rep, method, None))

    n_workers = max(1, mp.cpu_count() - 1)
    print(f"Running {len(tasks)} tasks on {n_workers} workers...")
    with mp.Pool(n_workers) as pool:
        pool.starmap(run_one, tasks)
