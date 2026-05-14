#!/usr/bin/env python
"""
Gibbs sampler for modified gap-shrinkage prior in sparse Gaussian regression.

Model
-----
Y | theta, sigma2 ~ N(X theta, sigma2 I_n)

Prior (lambda treated as fixed):
    p(theta, u | sigma2) 
      ∝ 1(|u_j| <= lam, j=1..p)
        × exp{ - alpha/sigma * sum_j (lam - |u_j|) |theta_j| }
        × exp{ - ||theta + u||^2 / (2 * tau2 * sigma2) }

Using the normal-exponential mixture,
    exp{ -kappa_j |theta_j| / sigma }
      = ∫ omega_j^{-1/2}
          exp{ -theta_j^2 / (2 sigma2 omega_j) - (kappa_j^2 / 2) omega_j }
        d omega_j,
where kappa_j = alpha * (lam - |u_j|).

Conditionally:
    theta | u, omega, sigma2 ~ N(m0, sigma2 * diag(v0))  [prior]
    sigma2 | u, omega, y     ~ IG(a0 + n/2, b0 + 0.5 * quad)
    1/omega_j | theta_j,u_j,sigma2 ~ Inverse-Gaussian(mu_j, lambda_j)

We update u_j by reflected random-walk Metropolis on [-lam, lam].

The data-generation code below matches exp1_sparse_regression.py.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import cho_factor, cho_solve


# ---------------------------------------------------------------------------
# Data generation (copied from exp1_sparse_regression.py)
# ---------------------------------------------------------------------------
S_TRUE = 5


def make_data(n: int, p: int, seed: int):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    nz = rng.choice(p, size=S_TRUE, replace=False)
    theta0 = np.zeros(p)
    theta0[nz] = rng.choice([-4, -2, 2, 4], size=S_TRUE)
    Y = X @ theta0 + rng.standard_normal(n)
    return X, Y, theta0


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
@dataclass
class GibbsState:
    theta: np.ndarray
    u: np.ndarray
    omega: np.ndarray
    sigma2: float


@dataclass
class HyperParams:
    alpha: float
    lam: float
    tau2: float
    a0: float = 1.0
    b0: float = 1.0
    u_step: float = 0.15


def reflect_to_interval(x: float, lo: float, hi: float) -> float:
    """Reflect x into [lo, hi]."""
    width = hi - lo
    if width <= 0:
        raise ValueError("Need hi > lo")
    y = (x - lo) % (2.0 * width)
    if y <= width:
        return lo + y
    return hi - (y - width)


def sample_inverse_gamma(rng: np.random.Generator, shape: float, scale: float) -> float:
    """Sample IG(shape, scale) with density proportional to x^{-shape-1} exp(-scale/x)."""
    return 1.0 / rng.gamma(shape=shape, scale=1.0 / scale)


def sample_inverse_gaussian(rng: np.random.Generator, mu: float, lam: float) -> float:
    """Michael-Schucany-Haas sampler for IGauss(mu, lam)."""
    if not np.isfinite(mu) or mu <= 0:
        raise ValueError(f"mu must be > 0, got {mu}")
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError(f"lam must be > 0, got {lam}")

    v = rng.standard_normal()
    y = v * v
    x = (
        mu
        + (mu * mu * y) / (2.0 * lam)
        - (mu / (2.0 * lam)) * math.sqrt(4.0 * mu * lam * y + mu * mu * y * y)
    )
    u = rng.uniform()
    if u <= mu / (mu + x):
        return x
    return (mu * mu) / x


def sample_phi_posterior(
    rng: np.random.Generator,
    X: np.ndarray,
    y_tilde: np.ndarray,
    d: np.ndarray,
) -> np.ndarray:
    """
    Sample phi from N(mu, Sigma),
      Sigma = (X'X + D^{-1})^{-1},  mu = Sigma X' y_tilde,
    with D = diag(d), via Bhattacharya et al. (2016).
    """
    n, p = X.shape
    z = rng.normal(size=p) * np.sqrt(d)
    delta = rng.normal(size=n)
    v = X @ z + delta
    A = np.eye(n) + (X * d[np.newaxis, :]) @ X.T
    cA = cho_factor(A, lower=True, check_finite=False)
    w = cho_solve(cA, y_tilde - v, check_finite=False)
    return z + d * (X.T @ w)


# ---------------------------------------------------------------------------
# Full conditionals / log kernels
# ---------------------------------------------------------------------------

def prior_mean_var(u: np.ndarray, omega: np.ndarray, tau2: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prior for theta | u, omega, sigma2 is N(m0, sigma2 * diag(v0)).
    """
    q0 = 1.0 / omega + 1.0 / tau2
    v0 = 1.0 / q0
    m0 = - (v0 / tau2) * u
    return m0, v0


def sample_sigma2_collapsed(
    rng: np.random.Generator,
    X: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    omega: np.ndarray,
    hp: HyperParams,
) -> float:
    """
    Sample sigma2 | y, u, omega with theta integrated out.
    """
    m0, v0 = prior_mean_var(u, omega, hp.tau2)
    resid = y - X @ m0
    A = np.eye(X.shape[0]) + (X * v0[np.newaxis, :]) @ X.T
    cA = cho_factor(A, lower=True, check_finite=False)
    quad = resid @ cho_solve(cA, resid, check_finite=False)
    shape = hp.a0 + 0.5 * X.shape[0]
    scale = hp.b0 + 0.5 * quad
    return sample_inverse_gamma(rng, shape=shape, scale=scale)


def sample_theta(
    rng: np.random.Generator,
    X: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    omega: np.ndarray,
    sigma2: float,
    tau2: float,
) -> np.ndarray:
    """
    Sample theta | y, u, omega, sigma2.
    Prior: theta ~ N(m0, sigma2 * diag(v0)).
    """
    m0, v0 = prior_mean_var(u, omega, tau2)
    y_tilde = (y - X @ m0) / math.sqrt(sigma2)
    phi = sample_phi_posterior(rng, X, y_tilde, v0)
    return m0 + math.sqrt(sigma2) * phi


def sample_omega(
    rng: np.random.Generator,
    theta: np.ndarray,
    u: np.ndarray,
    sigma2: float,
    alpha: float,
    lam: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """
    Sample omega via eta_j = 1 / omega_j ~ IGauss(mu_j, lambda_j).
    If kappa_j is numerically zero, fall back to a large omega draw.
    """
    p = theta.shape[0]
    omega = np.empty(p)
    sigma = math.sqrt(sigma2)

    for j in range(p):
        kappa = alpha * max(lam - abs(u[j]), 0.0)
        th_abs = abs(theta[j])
        if kappa < eps:
            # When kappa=0 the exponential mixing prior degenerates and the
            # conditional becomes very diffuse. We regularize numerically.
            omega[j] = 1e8
            continue
        if th_abs < eps:
            omega[j] = 1.0 / rng.gamma(shape=0.5, scale=2.0 / (kappa * kappa))
            continue
        mu = kappa * sigma / th_abs
        lam_ig = kappa * kappa
        eta = sample_inverse_gaussian(rng, mu=mu, lam=lam_ig)
        omega[j] = 1.0 / eta
    return omega


def log_u_kernel(
    uj: float,
    thetaj: float,
    omegaj: float,
    sigma2: float,
    alpha: float,
    lam: float,
    tau2: float,
) -> float:
    if abs(uj) > lam:
        return -np.inf
    kappa = alpha * (lam - abs(uj))
    return -0.5 * (kappa * kappa) * omegaj - 0.5 * ((thetaj + uj) ** 2) / (tau2 * sigma2)


def update_u_metropolis(
    rng: np.random.Generator,
    theta: np.ndarray,
    u: np.ndarray,
    omega: np.ndarray,
    sigma2: float,
    hp: HyperParams,
) -> Tuple[np.ndarray, float]:
    """Coordinatewise reflected random-walk MH for u_j in [-lam, lam]."""
    p = len(u)
    accepts = 0
    out = u.copy()

    for j in range(p):
        cur = out[j]
        prop = reflect_to_interval(cur + hp.u_step * rng.standard_normal(), -hp.lam, hp.lam)
        lcur = log_u_kernel(cur, theta[j], omega[j], sigma2, hp.alpha, hp.lam, hp.tau2)
        lprop = log_u_kernel(prop, theta[j], omega[j], sigma2, hp.alpha, hp.lam, hp.tau2)
        if np.log(rng.uniform()) < (lprop - lcur):
            out[j] = prop
            accepts += 1
    return out, accepts / p


# ---------------------------------------------------------------------------
# Gibbs sampler
# ---------------------------------------------------------------------------

def initialize_state(X: np.ndarray, y: np.ndarray, hp: HyperParams) -> GibbsState:
    n, p = X.shape
    ridge = 1.0
    theta_init = np.linalg.solve(X.T @ X + ridge * np.eye(p), X.T @ y)
    u_init = np.clip(-0.25 * theta_init, -0.5 * hp.lam, 0.5 * hp.lam)
    omega_init = np.ones(p)
    resid = y - X @ theta_init
    sigma2_init = float((resid @ resid) / max(n, 1))
    sigma2_init = max(sigma2_init, 0.1)
    return GibbsState(theta=theta_init, u=u_init, omega=omega_init, sigma2=sigma2_init)


def gibbs_sampler(
    X: np.ndarray,
    y: np.ndarray,
    n_burn: int,
    n_samp: int,
    hp: HyperParams,
    seed: int = 1,
    store_theta: bool = True,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    state = initialize_state(X, y, hp)
    p = X.shape[1]
    n_keep = n_samp

    out_sigma2 = np.empty(n_keep)
    out_u = np.empty((n_keep, p))
    out_omega = np.empty((n_keep, p))
    out_theta = np.empty((n_keep, p)) if store_theta else None
    acc_trace = np.empty(n_burn + n_samp)

    total_iter = n_burn + n_samp
    keep_idx = 0

    for it in range(total_iter):
        state.u, acc = update_u_metropolis(rng, state.theta, state.u, state.omega, state.sigma2, hp)
        acc_trace[it] = acc

        state.omega = sample_omega(rng, state.theta, state.u, state.sigma2, hp.alpha, hp.lam)
        state.sigma2 = sample_sigma2_collapsed(rng, X, y, state.u, state.omega, hp)
        state.theta = sample_theta(rng, X, y, state.u, state.omega, state.sigma2, hp.tau2)

        if it >= n_burn:
            out_sigma2[keep_idx] = state.sigma2
            out_u[keep_idx] = state.u
            out_omega[keep_idx] = state.omega
            if store_theta:
                out_theta[keep_idx] = state.theta
            keep_idx += 1

        if (it + 1) % 100 == 0 or it == total_iter - 1:
            print(
                f"iter {it+1:5d}/{total_iter} | sigma2={state.sigma2:8.4f} | "
                f"u-acc={acc:6.3f}"
            )

    result = {
        "sigma2": out_sigma2,
        "u": out_u,
        "omega": out_omega,
        "u_accept": acc_trace,
    }
    if store_theta:
        result["theta"] = out_theta
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Modified gap-shrinkage Gibbs sampler")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--p", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=200.0)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--tau2", type=float, default=1.0)
    parser.add_argument("--burn", type=int, default=1000)
    parser.add_argument("--samp", type=int, default=1000)
    parser.add_argument("--u-step", type=float, default=0.15)
    parser.add_argument("--out", type=str, default="/mnt/data/gibbs_gap_shrink_modified_run.npz")
    args = parser.parse_args()

    X, y, theta0 = make_data(args.n, args.p, seed=1000 * args.seed)
    hp = HyperParams(
        alpha=args.alpha,
        lam=args.lam,
        tau2=args.tau2,
        a0=1.0,
        b0=1.0,
        u_step=args.u_step,
    )

    draws = gibbs_sampler(X, y, n_burn=args.burn, n_samp=args.samp, hp=hp, seed=1000 * args.seed + 1)

    theta_mean = draws["theta"].mean(axis=0)
    mse = float(np.mean((theta_mean - theta0) ** 2))
    print(f"Posterior mean MSE vs theta0: {mse:.4f}")
    print(f"Mean sigma2: {draws['sigma2'].mean():.4f}")
    print(f"Mean u acceptance: {draws['u_accept'].mean():.3f}")

    np.savez_compressed(
        args.out,
        X=X,
        y=y,
        theta0=theta0,
        alpha=hp.alpha,
        lam=hp.lam,
        tau2=hp.tau2,
        sigma2=draws["sigma2"],
        theta=draws["theta"],
        u=draws["u"],
        omega=draws["omega"],
        u_accept=draws["u_accept"],
    )
    print(f"Saved draws to {args.out}")


if __name__ == "__main__":
    main()
