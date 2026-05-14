#!/usr/bin/env python
"""
Experiment 1 — Data-augmented Gibbs sampler for the gap-shrinkage prior.
Does NOT overwrite exp1_sparse_regression.py.
Run with:  mamba run -n leo python exp1_gibbs.py

Augmented model (exact augmentations):
  Y | theta, sigma2       ~ N(X theta, sigma2 I_n)
  theta_j | tau_j         ~ N(0, 1/tau_j)
    [gap penalty: exp(-c_j|theta_j|) = ∫ N(theta_j;0,1/tau_j) Exp(tau_j;c_j²/2) dtau_j]
  tau_j  ~ Exp(rate = c_j²/2)
  (theta_j+u_j) | sigma2, xi2_j ~ N(0, sigma2 xi2_j)
    [Cauchy: ∫ N(theta+u;0,sigma2 xi2) InvGamma(xi2;½,½) dxi2]
  xi2_j  ~ InvGamma(½, ½)
  sigma  ~ HalfNormal(1)
  lam_raw ~ Gamma(2, 1);  lam = sigma * lam_raw
  u_raw_j ~ Uniform(-1, 1);  u_j = lam * u_raw_j
  c_j = alpha * sigma * lam_raw * (1 - |u_raw_j|)

Gibbs updates:
  theta  : block Gaussian via Cholesky of p×p precision
  tau    : elementwise InvGaussian
  xi2    : elementwise InvGamma
  sigma2 : scalar MH on log(sigma2)
  lam_raw: scalar MH on log(lam_raw)
  u_raw  : elementwise MH (vectorized, j's independent given others)
"""

from __future__ import annotations
import numpy as np
import os, time, itertools
import multiprocessing as mp
import arviz as az
import xarray as xr

# ─────────────────────────────────────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────────────────────────────────────
NS        = [200]
PS        = [500]
ALPHA     = 1000
N_REPS    = 20
N_WARMUP  = 1000
N_SAMP    = 1000
S_TRUE    = 5
METHOD    = "gap-shrink-gibbs"
ALPHA_TAG = "1000"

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
    y  = rng.standard_normal(size=mu.shape) ** 2
    mu2 = mu * mu
    x = (mu + mu2 * y / (2.0 * lam)
         - (mu / (2.0 * lam)) * np.sqrt(np.maximum(4.0 * mu * lam * y + mu2 * y * y, 0.0)))
    x = np.maximum(x, 1e-30)
    flip = rng.uniform(size=mu.shape) > mu / (mu + x)
    x[flip] = mu2[flip] / x[flip]
    return np.maximum(x, 1e-30)


# ─────────────────────────────────────────────────────────────────────────────
# Gibbs sampler
# ─────────────────────────────────────────────────────────────────────────────
def gibbs_gap_shrink(X, Y, alpha, n_warmup, n_samples, seed):
    rng = np.random.default_rng(seed)
    n, p = X.shape

    # Precompute fixed quantities
    XtX = X.T @ X        # p×p
    XtY = X.T @ Y        # p-dim
    diag_idx = (np.arange(p), np.arange(p))

    # ── Initialize state ─────────────────────────────────────────────────────
    theta   = np.zeros(p)
    tau     = np.ones(p)    # 1/psi (precision for gap-penalty augmentation)
    xi2     = np.ones(p)    # variance factor for Cauchy augmentation
    sigma2  = 1.0
    lam_raw = 1.0
    u_raw   = np.zeros(p)   # u_j = sigma*lam_raw*u_raw_j ∈ (-lam, lam)

    # MH step sizes (adapted during warmup)
    step_sig = 0.3
    step_lam = 0.3
    step_u   = 0.4

    adapt_every = 50
    n_acc_sig   = 0
    n_acc_lam   = 0
    n_acc_u     = np.zeros(p, dtype=np.int64)

    # ── Storage ──────────────────────────────────────────────────────────────
    s_theta   = np.empty((n_samples, p))
    s_sigma   = np.empty(n_samples)
    s_lam_raw = np.empty(n_samples)

    # ── Log-conditional functions (terms relevant to each MH variable) ────────
    def _lc_sigma2(s):
        """Log-conditional for sigma2=s; theta,tau,xi2,lam_raw,u_raw fixed."""
        if s <= 0.0:
            return -np.inf
        sq  = np.sqrt(s)
        u_  = sq * lam_raw * u_raw
        c_  = alpha * sq * lam_raw * (1.0 - np.abs(u_raw))
        cs  = np.maximum(c_, 1e-30)
        resid = Y - X @ theta
        lp  = -0.5 * n * np.log(s) - 0.5 * np.dot(resid, resid) / s          # likelihood
        lp += -0.5 * p * np.log(s) - 0.5 * np.sum((theta + u_) ** 2 / (s * xi2))  # Cauchy
        lp += np.sum(2.0 * np.log(cs) - 0.5 * c_ ** 2 * tau)                 # tau prior
        lp += -np.log(s)                                                       # Jeffreys p(sigma) ∝ 1/sigma
        lp += 0.5 * p * np.log(s)                                             # +p*log(lam), lam=sqrt(s)*lam_raw
        return lp

    def _lc_lam_raw(lr):
        """Log-conditional for lam_raw=lr; theta,tau,xi2,sigma2,u_raw fixed."""
        if lr <= 0.0:
            return -np.inf
        sq  = np.sqrt(sigma2)
        u_  = sq * lr * u_raw
        c_  = alpha * sq * lr * (1.0 - np.abs(u_raw))
        cs  = np.maximum(c_, 1e-30)
        lp  = -0.5 * p * np.log(sigma2) - 0.5 * np.sum((theta + u_) ** 2 / (sigma2 * xi2))
        lp += np.sum(2.0 * np.log(cs) - 0.5 * c_ ** 2 * tau)
        lp += np.log(lr) - lr                                                  # Gamma(2, 1) prior on lam_raw
        lp += p * np.log(lr)                                                   # +p*log(lam), lam=sqrt(sigma2)*lr
        return lp

    def _lc_u_vec(ur):
        """Log-conditional for each u_raw_j=ur_j (elementwise, independent per j)."""
        sq  = np.sqrt(sigma2)
        u_  = sq * lam_raw * ur
        c_  = alpha * sq * lam_raw * (1.0 - np.abs(ur))
        cs  = np.maximum(c_, 1e-30)
        lc_j = -0.5 * (theta + u_) ** 2 / (sigma2 * xi2)         # Cauchy term
        lt_j =  2.0 * np.log(cs) - 0.5 * c_ ** 2 * tau            # tau prior term
        return lc_j + lt_j   # shape (p,)

    # ── Main Gibbs loop ───────────────────────────────────────────────────────
    total = n_warmup + n_samples
    for it in range(total):
        sigma = np.sqrt(sigma2)
        u = sigma * lam_raw * u_raw
        c = np.maximum(alpha * sigma * lam_raw * (1.0 - np.abs(u_raw)), 1e-30)

        # 1. theta | tau, xi2, sigma2, u_raw: block Gaussian via Woodbury
        #    P = Phi^T Phi + D,  Phi = X/sigma,  D = diag(d)
        #    Sample via perturbation trick (Orieux et al.):
        #      theta = D^{-1}(b_pert) - D^{-1} Phi^T M^{-1} Phi D^{-1} b_pert
        #    where b_pert = b + D*eps - Phi^T*delta,  M = Phi D^{-1} Phi^T + I  (n x n)
        #    Cov(theta) = P^{-1}  (verified by D + Phi^T Phi = P)
        d     = tau + 1.0 / (sigma2 * xi2)             # diagonal precision, shape (p,)
        d_inv = 1.0 / d
        Phi   = X / sigma                               # n x p
        b     = XtY / sigma2 - u / (sigma2 * xi2)      # p-dim RHS

        eps   = rng.standard_normal(p) * np.sqrt(d_inv)          # ~ N(0, D^{-1})
        delta = rng.standard_normal(n)                            # ~ N(0, I_n)
        b_p   = b + d * eps - Phi.T @ delta                      # perturbed RHS
        M     = (Phi * d_inv) @ Phi.T + np.eye(n)                # n x n
        w     = np.linalg.solve(M, Phi @ (d_inv * b_p))          # n-dim
        theta = d_inv * b_p - d_inv * (Phi.T @ w)                # p-dim sample

        # 2. tau | theta, c: InvGauss(mu=c/|theta|, lambda=c^2)
        abs_theta = np.maximum(np.abs(theta), 1e-10)
        tau = sample_invgauss(c / abs_theta, c ** 2, rng)

        # 3. xi2 | theta, u, sigma2: InvGamma(3/2, (sigma2+(theta+u)^2)/(2*sigma2))
        u = sigma * lam_raw * u_raw   # recompute after theta updated
        beta_ig = (sigma2 + (theta + u) ** 2) / (2.0 * sigma2)
        xi2 = np.maximum(beta_ig / rng.standard_gamma(1.5, size=p), 1e-30)

        # 4. sigma2: scalar MH on log(sigma2)
        log_s   = np.log(sigma2)
        log_sp  = log_s + step_sig * rng.standard_normal()
        log_a   = (_lc_sigma2(np.exp(log_sp)) - _lc_sigma2(sigma2)
                   + log_sp - log_s)   # Jacobian term for log-scale proposal
        if np.log(rng.uniform()) < log_a:
            sigma2 = np.exp(log_sp)
            sigma  = np.sqrt(sigma2)
            if it < n_warmup:
                n_acc_sig += 1

        # 5. lam_raw: scalar MH on log(lam_raw)
        log_lr  = np.log(lam_raw)
        log_lrp = log_lr + step_lam * rng.standard_normal()
        log_a   = (_lc_lam_raw(np.exp(log_lrp)) - _lc_lam_raw(lam_raw)
                   + log_lrp - log_lr)
        if np.log(rng.uniform()) < log_a:
            lam_raw = np.exp(log_lrp)
            if it < n_warmup:
                n_acc_lam += 1

        # 6. u_raw: elementwise MH (vectorized; j's are independent given others)
        u_prop = np.clip(u_raw + step_u * rng.standard_normal(p), -1.0 + 1e-8, 1.0 - 1e-8)
        log_a_u = _lc_u_vec(u_prop) - _lc_u_vec(u_raw)   # symmetric proposal
        accept_u = rng.uniform(size=p) < np.exp(np.minimum(log_a_u, 0.0))
        u_raw = np.where(accept_u, u_prop, u_raw)
        if it < n_warmup:
            n_acc_u += accept_u.astype(np.int64)

        # Adapt step sizes during warmup
        if it < n_warmup and (it + 1) % adapt_every == 0:
            r_sig = n_acc_sig / adapt_every
            r_lam = n_acc_lam / adapt_every
            r_u   = n_acc_u.mean() / adapt_every
            step_sig = float(np.clip(step_sig * (2.0 if r_sig > 0.44 else 0.5), 0.01, 3.0))
            step_lam = float(np.clip(step_lam * (2.0 if r_lam > 0.44 else 0.5), 0.01, 3.0))
            step_u   = float(np.clip(step_u   * (2.0 if r_u   > 0.44 else 0.5), 0.02, 2.0))
            n_acc_sig = 0
            n_acc_lam = 0
            n_acc_u[:] = 0

        # Store post-warmup samples
        if it >= n_warmup:
            idx = it - n_warmup
            s_theta[idx]   = theta
            s_sigma[idx]   = np.sqrt(sigma2)
            s_lam_raw[idx] = lam_raw

    return s_theta, s_sigma, s_lam_raw


# ─────────────────────────────────────────────────────────────────────────────
# Wrap raw samples into ArviZ InferenceData
# ─────────────────────────────────────────────────────────────────────────────
def to_idata(theta_s, sigma_s, lam_raw_s):
    n_samp, p = theta_s.shape
    posterior = xr.Dataset(
        {
            "theta":   (["chain", "draw", "theta_dim_0"], theta_s[np.newaxis]),
            "sigma":   (["chain", "draw"],                sigma_s[np.newaxis]),
            "lam_raw": (["chain", "draw"],                lam_raw_s[np.newaxis]),
        },
        coords={
            "chain":       [0],
            "draw":        np.arange(n_samp),
            "theta_dim_0": np.arange(p),
        },
    )
    return az.InferenceData(posterior=posterior)


# ─────────────────────────────────────────────────────────────────────────────
# Per-replicate runner
# ─────────────────────────────────────────────────────────────────────────────
def run_one(n, p, rep):
    data_seed = 1000 * rep
    run_seed  = 1000 * rep + 1
    X, Y, theta0 = make_data(n, p, data_seed)

    t0 = time.perf_counter()
    theta_s, sigma_s, lam_raw_s = gibbs_gap_shrink(
        X, Y, ALPHA, n_warmup=N_WARMUP, n_samples=N_SAMP, seed=run_seed,
    )
    elapsed = time.perf_counter() - t0

    idata = to_idata(theta_s, sigma_s, lam_raw_s)
    idata.attrs.update(dict(
        rep=rep, n=n, p=p,
        method=METHOD, alpha=ALPHA_TAG,
        theta0=theta0.tolist(),
        elapsed_sec=elapsed,
        seed=run_seed,
    ))
    fname = f"rep{rep:03d}_n{n}_p{p}_method{METHOD}_alpha{ALPHA_TAG}.nc"
    idata.to_netcdf(os.path.join(RESULTS_DIR, fname))
    print(f"[exp1-gibbs] saved {fname}  ({elapsed:.1f}s)")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tasks = [(n, p, rep)
             for n, p, rep in itertools.product(NS, PS, range(N_REPS))]
    print(f"Running {len(tasks)} tasks sequentially...")
    for args in tasks:
        run_one(*args)
