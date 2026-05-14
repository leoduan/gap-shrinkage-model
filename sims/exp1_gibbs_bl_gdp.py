#!/usr/bin/env python
"""
Experiment 1 — Data-augmented Gibbs samplers for Bayes Lasso and GDP.
Does NOT overwrite exp1_sparse_regression.py or exp1_gibbs.py.
Run with:  mamba run -n leo python exp1_gibbs_bl_gdp.py

=== Bayes Lasso Gibbs ===
Model (matches model_bayes_lasso in exp1_sparse_regression.py):
  Y | theta, sigma2     ~ N(X theta, sigma2 I_n)
  theta_j | psi_j       ~ N(0, psi_j)     [scale mixture of Normals]
  psi_j                 ~ Exp(rate = lam^2 / (2*sigma^2))
  lam                   ~ Gamma(1, 1)
  sigma                 ~ HalfNormal(1)

Sufficient stat:  tau_j = 1/psi_j  ~ InvGauss(mu = lam/(sigma*|theta_j|),
                                                lambda_ig = lam^2/sigma^2)

=== GDP Gibbs ===
Model (matches model_gdp in exp1_sparse_regression.py):
  Y | theta, sigma2     ~ N(X theta, sigma2 I_n)
  theta_j | psi_j       ~ N(0, psi_j)
  psi_j | xi_j          ~ Exp(rate = 1 / (2*sigma^2*xi_j^2))
  xi_j | eta            ~ Gamma(2, eta)   [rate parameterization]
  eta                   ~ Gamma(1, 1)
  sigma                 ~ HalfNormal(1)

Sufficient stat:  tau_j = 1/psi_j  ~ InvGauss(mu = 1/(sigma*xi_j*|theta_j|),
                                                lambda_ig = 1/(sigma^2*xi_j^2))

In both models the theta block uses the Woodbury perturbation trick:
  P = diag(tau) + X'X/sigma^2  (n<<p, so we solve an n×n system)
"""

from __future__ import annotations
import numpy as np
import os, time, itertools
import arviz as az
import xarray as xr

# ─────────────────────────────────────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────────────────────────────────────
NS        = [200]
PS        = [500]
N_REPS    = 20
N_WARMUP  = 1000
N_SAMP    = 1000
S_TRUE    = 5

SIMS_DIR    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SIMS_DIR, "results", "exp1")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Data generation (identical seeds to exp1_sparse_regression.py)
# ─────────────────────────────────────────────────────────────────────────────
def make_data(n, p, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    nz = rng.choice(p, size=S_TRUE, replace=False)
    theta0 = np.zeros(p)
    theta0[nz] = rng.choice([-4, -2, 2, 4], size=S_TRUE)
    Y = X @ theta0 + rng.standard_normal(n)
    return X, Y, theta0


# ─────────────────────────────────────────────────────────────────────────────
# Inverse-Gaussian sampler (Michael-Schucany-Haas Wigner, vectorized)
# ─────────────────────────────────────────────────────────────────────────────
def sample_invgauss(mu, lam, rng):
    """Sample X ~ InvGauss(mu, lambda) elementwise (mu, lam: positive arrays)."""
    y   = rng.standard_normal(size=mu.shape) ** 2
    mu2 = mu * mu
    x   = (mu + mu2 * y / (2.0 * lam)
           - (mu / (2.0 * lam)) * np.sqrt(np.maximum(4.0 * mu * lam * y + mu2 * y * y, 0.0)))
    x   = np.maximum(x, 1e-30)
    flip = rng.uniform(size=mu.shape) > mu / (mu + x)
    x[flip] = mu2[flip] / x[flip]
    return np.maximum(x, 1e-30)


# ─────────────────────────────────────────────────────────────────────────────
# Shared Woodbury theta sampler
# ─────────────────────────────────────────────────────────────────────────────
def _sample_theta_woodbury(X, XtY, tau, sigma2, rng):
    """
    Sample theta | tau, sigma2, Y from N(P^{-1} b, P^{-1})
    where P = diag(tau) + X'X / sigma2, b = X'Y / sigma2.
    Uses n×n Woodbury identity (efficient when p >> n).
    """
    n, p  = X.shape
    sigma = np.sqrt(sigma2)
    d_inv = 1.0 / tau                          # shape (p,)
    Phi   = X / sigma                          # n × p
    b     = XtY / sigma2                       # p-dim RHS

    eps   = rng.standard_normal(p) * np.sqrt(d_inv)    # ~ N(0, D^{-1})
    delta = rng.standard_normal(n)                      # ~ N(0, I_n)
    b_p   = b + tau * eps - Phi.T @ delta               # perturbed RHS
    M     = (Phi * d_inv) @ Phi.T + np.eye(n)          # n × n
    w     = np.linalg.solve(M, Phi @ (d_inv * b_p))    # n-dim
    return d_inv * b_p - d_inv * (Phi.T @ w)           # p-dim


# ─────────────────────────────────────────────────────────────────────────────
# Bayes Lasso Gibbs sampler
# ─────────────────────────────────────────────────────────────────────────────
def gibbs_bayes_lasso(X, Y, n_warmup, n_samples, seed):
    """
    Parametrization: theta_j | psi_j, sigma2 ~ N(0, sigma2 * psi_j)
                     psi_j ~ Exp(rate = lam^2 / 2)     [no sigma2 in rate]
    so marginal p(theta_j | sigma2, lam) = Laplace(0, sigma/lam).

    Because sigma2 factors out of the prior covariance, p(Y | sigma2, tau) has
    covariance sigma2 * (I + X diag(1/tau) X'), enabling a marginal sigma2
    update with theta integrated out.
    """
    rng = np.random.default_rng(seed)
    n, p = X.shape

    XtY = X.T @ Y

    # ── Initialise ────────────────────────────────────────────────────────────
    theta  = np.zeros(p)
    tau    = np.ones(p)    # tau_j = 1/psi_j
    sigma2 = 1.0
    lam    = 1.0

    step_lam = 0.3
    adapt_every = 50
    n_acc_lam = 0

    # ── Storage ───────────────────────────────────────────────────────────────
    s_theta = np.empty((n_samples, p))
    s_sigma = np.empty(n_samples)
    s_lam   = np.empty(n_samples)

    # ── Main loop ─────────────────────────────────────────────────────────────
    total = n_warmup + n_samples
    for it in range(total):
        sigma = np.sqrt(sigma2)

        # 1. theta | tau, sigma2: Woodbury
        #    Prior precision: diag(tau / sigma2)  [from N(0, sigma2*psi_j)]
        theta = _sample_theta_woodbury(X, XtY, tau / sigma2, sigma2, rng)

        # 2. tau_j | theta_j, sigma, lam:
        #    InvGauss(mu = lam*sigma / |theta_j|,  lambda_ig = lam^2)
        abs_theta = np.maximum(np.abs(theta), 1e-10)
        mu_ig  = lam * sigma / abs_theta
        lam_ig = lam ** 2
        tau = sample_invgauss(mu_ig, np.full(p, lam_ig), rng)

        # 3. sigma2 | Y, tau: direct InvGamma(n/2, Q/2) draw (theta integrated out,
        #    Jeffreys prior p(sigma2) ∝ 1/sigma2)
        #    Marginal: Y | sigma2, tau ~ N(0, sigma2 * A),  A = I + X diag(1/tau) X'
        #    => sigma2 | Y, tau ~ InvGamma(n/2,  Q/2),  Q = Y' A^{-1} Y
        A      = (X * (1.0 / tau)) @ X.T + np.eye(n)          # n×n
        L      = np.linalg.cholesky(A)
        Ainv_Y = np.linalg.solve(L.T, np.linalg.solve(L, Y))
        Q      = float(Y @ Ainv_Y)
        sigma2 = 1.0 / rng.gamma(shape=n / 2.0, scale=2.0 / Q)
        sigma  = np.sqrt(sigma2)

        # 4. lam | tau: MH on log(lam)   (sigma2 absent — psi_j ~ Exp(lam²/2) has no sigma)
        #    log p(lam | tau) ∝ 2p*log(lam) - lam - lam²/2 * Σ(1/tau_j)
        psi_sum = np.sum(1.0 / tau)

        def _lc_lam(lr):
            if lr <= 0.0:
                return -np.inf
            lp  = 2.0 * p * np.log(lr) - lr
            lp -= lr ** 2 * psi_sum / 2.0
            return lp

        log_lr  = np.log(lam)
        log_lrp = log_lr + step_lam * rng.standard_normal()
        log_a   = (_lc_lam(np.exp(log_lrp)) - _lc_lam(lam)
                   + log_lrp - log_lr)
        if np.log(rng.uniform()) < log_a:
            lam = np.exp(log_lrp)
            if it < n_warmup:
                n_acc_lam += 1

        # Adapt lam step size during warmup
        if it < n_warmup and (it + 1) % adapt_every == 0:
            r_lam = n_acc_lam / adapt_every
            step_lam = float(np.clip(step_lam * (2.0 if r_lam > 0.44 else 0.5), 0.01, 3.0))
            n_acc_lam = 0

        if it >= n_warmup:
            idx = it - n_warmup
            s_theta[idx] = theta
            s_sigma[idx] = sigma
            s_lam[idx]   = lam

    return s_theta, s_sigma, s_lam


# ─────────────────────────────────────────────────────────────────────────────
# GDP Gibbs sampler
# ─────────────────────────────────────────────────────────────────────────────
def gibbs_gdp(X, Y, n_warmup, n_samples, seed):
    """
    Parametrization: theta_j | psi_j, sigma2 ~ N(0, sigma2 * psi_j)
                     psi_j | xi_j ~ Exp(1 / (2*xi_j^2))   [no sigma2 in rate]
                     xi_j | eta   ~ Gamma(2, eta)
                     eta          ~ Gamma(1, 1)
    so marginal p(theta_j | xi_j, sigma2) = Laplace(0, sigma*xi_j).

    sigma2 | Y, tau ~ InvGamma(n/2, Q/2)  [Jeffreys prior, theta integrated out]
    xi update has no sigma2 dependence (sigma2 absent from psi | xi prior).
    """
    rng = np.random.default_rng(seed)
    n, p = X.shape

    XtY = X.T @ Y

    # ── Initialise ────────────────────────────────────────────────────────────
    theta  = np.zeros(p)
    tau    = np.ones(p)    # tau_j = 1/psi_j
    xi     = np.ones(p)    # local scale for Laplace
    sigma2 = 1.0
    eta    = 1.0

    step_xi  = 0.4
    adapt_every = 50
    n_acc_xi  = np.zeros(p, dtype=np.int64)

    # ── Storage ───────────────────────────────────────────────────────────────
    s_theta = np.empty((n_samples, p))
    s_sigma = np.empty(n_samples)
    s_eta   = np.empty(n_samples)

    # ── Main loop ─────────────────────────────────────────────────────────────
    total = n_warmup + n_samples
    for it in range(total):
        sigma = np.sqrt(sigma2)

        # 1. theta | tau, sigma2: Woodbury
        #    Prior precision: diag(tau / sigma2)  [from N(0, sigma2*psi_j)]
        theta = _sample_theta_woodbury(X, XtY, tau / sigma2, sigma2, rng)

        # 2. tau_j | theta_j, xi_j, sigma:
        #    psi_j | xi_j ~ Exp(1/(2*xi_j^2))  [no sigma2 in rate]
        #    => tau_j ~ InvGauss(mu = sigma/(xi_j*|theta_j|),  lambda_ig = 1/xi_j^2)
        abs_theta = np.maximum(np.abs(theta), 1e-10)
        mu_ig  = sigma / (xi * abs_theta)
        lam_ig = 1.0 / xi ** 2
        tau = sample_invgauss(mu_ig, lam_ig, rng)

        # 3. xi: vectorized MH on log(xi_j)
        #    p(xi_j | tau_j, eta) ∝ Gamma(xi_j; 2, eta) * Exp(1/tau_j; 1/(2*xi_j^2))
        #    On v_j = log xi_j (Jacobian cancels, leaving):
        #      log p(v_j) ∝ -eta*exp(v_j) - 1/(2*exp(2*v_j)*tau_j)
        #    [sigma2 absent because psi_j ~ Exp(1/(2*xi_j^2)) has no sigma2]
        def _lc_xi_log(vxi):
            xi_ = np.exp(vxi)
            return -eta * xi_ - 1.0 / (2.0 * xi_ ** 2 * tau)

        log_xi  = np.log(xi)
        log_xip = log_xi + step_xi * rng.standard_normal(p)
        log_a_xi = _lc_xi_log(log_xip) - _lc_xi_log(log_xi)
        accept_xi = rng.uniform(size=p) < np.exp(np.minimum(log_a_xi, 0.0))
        xi = np.where(accept_xi, np.exp(log_xip), xi)
        if it < n_warmup:
            n_acc_xi += accept_xi.astype(np.int64)

        # 4. eta | xi: conjugate Gamma(2p+1, 1 + sum(xi))
        eta = rng.gamma(shape=2.0 * p + 1.0, scale=1.0 / (1.0 + xi.sum()))

        # 5. sigma2 | Y, tau: direct InvGamma(n/2, Q/2) draw (theta integrated out,
        #    Jeffreys prior p(sigma2) ∝ 1/sigma2)
        #    Marginal: Y | sigma2, tau ~ N(0, sigma2 * A),  A = I + X diag(1/tau) X'
        A      = (X * (1.0 / tau)) @ X.T + np.eye(n)
        L      = np.linalg.cholesky(A)
        Ainv_Y = np.linalg.solve(L.T, np.linalg.solve(L, Y))
        Q      = float(Y @ Ainv_Y)
        sigma2 = 1.0 / rng.gamma(shape=n / 2.0, scale=2.0 / Q)
        sigma  = np.sqrt(sigma2)

        # Adapt xi step size during warmup
        if it < n_warmup and (it + 1) % adapt_every == 0:
            r_xi = n_acc_xi.mean() / adapt_every
            step_xi = float(np.clip(step_xi * (2.0 if r_xi > 0.44 else 0.5), 0.02, 2.0))
            n_acc_xi[:] = 0

        if it >= n_warmup:
            idx = it - n_warmup
            s_theta[idx] = theta
            s_sigma[idx] = sigma
            s_eta[idx]   = eta

    return s_theta, s_sigma, s_eta


# ─────────────────────────────────────────────────────────────────────────────
# Wrap raw samples into ArviZ InferenceData
# ─────────────────────────────────────────────────────────────────────────────
def to_idata_bl(theta_s, sigma_s, lam_s):
    n_samp, p = theta_s.shape
    posterior = xr.Dataset(
        {
            "theta": (["chain", "draw", "theta_dim_0"], theta_s[np.newaxis]),
            "sigma": (["chain", "draw"],                sigma_s[np.newaxis]),
            "lam":   (["chain", "draw"],                lam_s[np.newaxis]),
        },
        coords={
            "chain":       [0],
            "draw":        np.arange(n_samp),
            "theta_dim_0": np.arange(p),
        },
    )
    return az.InferenceData(posterior=posterior)


def to_idata_gdp(theta_s, sigma_s, eta_s):
    n_samp, p = theta_s.shape
    posterior = xr.Dataset(
        {
            "theta": (["chain", "draw", "theta_dim_0"], theta_s[np.newaxis]),
            "sigma": (["chain", "draw"],                sigma_s[np.newaxis]),
            "eta":   (["chain", "draw"],                eta_s[np.newaxis]),
        },
        coords={
            "chain":       [0],
            "draw":        np.arange(n_samp),
            "theta_dim_0": np.arange(p),
        },
    )
    return az.InferenceData(posterior=posterior)


# ─────────────────────────────────────────────────────────────────────────────
# Per-replicate runners
# ─────────────────────────────────────────────────────────────────────────────
def run_one_bl(n, p, rep):
    data_seed = 1000 * rep
    run_seed  = 1000 * rep + 1
    X, Y, theta0 = make_data(n, p, data_seed)

    t0 = time.perf_counter()
    theta_s, sigma_s, lam_s = gibbs_bayes_lasso(
        X, Y, n_warmup=N_WARMUP, n_samples=N_SAMP, seed=run_seed,
    )
    elapsed = time.perf_counter() - t0

    method = "bayes-lasso-gibbs"
    alpha_tag = "na"
    idata = to_idata_bl(theta_s, sigma_s, lam_s)
    idata.attrs.update(dict(
        rep=rep, n=n, p=p,
        method=method, alpha=alpha_tag,
        theta0=theta0.tolist(),
        elapsed_sec=elapsed,
        seed=run_seed,
    ))
    fname = f"rep{rep:03d}_n{n}_p{p}_method{method}_alpha{alpha_tag}.nc"
    idata.to_netcdf(os.path.join(RESULTS_DIR, fname))
    print(f"[BL-gibbs]  saved {fname}  ({elapsed:.1f}s)")


def run_one_gdp(n, p, rep):
    data_seed = 1000 * rep
    run_seed  = 1000 * rep + 1
    X, Y, theta0 = make_data(n, p, data_seed)

    t0 = time.perf_counter()
    theta_s, sigma_s, eta_s = gibbs_gdp(
        X, Y, n_warmup=N_WARMUP, n_samples=N_SAMP, seed=run_seed,
    )
    elapsed = time.perf_counter() - t0

    method = "gdp-gibbs"
    alpha_tag = "na"
    idata = to_idata_gdp(theta_s, sigma_s, eta_s)
    idata.attrs.update(dict(
        rep=rep, n=n, p=p,
        method=method, alpha=alpha_tag,
        theta0=theta0.tolist(),
        elapsed_sec=elapsed,
        seed=run_seed,
    ))
    fname = f"rep{rep:03d}_n{n}_p{p}_method{method}_alpha{alpha_tag}.nc"
    idata.to_netcdf(os.path.join(RESULTS_DIR, fname))
    print(f"[GDP-gibbs] saved {fname}  ({elapsed:.1f}s)")


# ─────────────────────────────────────────────────────────────────────────────
# Main — run 20 reps of each model sequentially
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tasks = [(n, p, rep)
             for n, p, rep in itertools.product(NS, PS, range(N_REPS))]
    print(f"Running {len(tasks)} Bayes-Lasso-Gibbs tasks sequentially...")
    for args in tasks:
        run_one_bl(*args)

    print(f"\nRunning {len(tasks)} GDP-Gibbs tasks sequentially...")
    for args in tasks:
        run_one_gdp(*args)
