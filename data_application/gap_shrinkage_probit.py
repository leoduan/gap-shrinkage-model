from __future__ import annotations

import argparse
from pathlib import Path

from synthetic_panel import DEFAULT_N_TRIPS, DataBundle, ensure_default_bundle, load_bundle_npz

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import beta as beta_dist, invgamma, invgauss, truncnorm


TAU_BETA = 10.0
TAU_W = 1.0
ALPHA = 1000.0
Q = 5
RNG_SEED = 42
U_BOUND = 1.0 - 1e-6
EPS = 1e-8
OMEGA_A = 1.0
OMEGA_B = 1.0


def build_data(base: Path, sample_size: int = DEFAULT_N_TRIPS, sample_seed: int = RNG_SEED) -> DataBundle:
    data_path = base / "synthetic_data" / "synthetic_panel_data.npz"
    if data_path.exists():
        return load_bundle_npz(data_path)
    return ensure_default_bundle(data_path, n_trips=sample_size, seed=sample_seed)


def sample_truncated_probit_latent(y: np.ndarray, mu: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    p0 = ndtr(-mu)
    u = rng.uniform(size=y.shape)
    z = np.empty_like(mu)

    mask1 = y > 0.5
    lo = np.clip(p0[mask1], EPS, 1.0 - EPS)
    u1 = lo + (1.0 - lo) * u[mask1]
    z[mask1] = mu[mask1] + ndtri(np.clip(u1, EPS, 1.0 - EPS))

    mask0 = ~mask1
    hi = np.clip(p0[mask0], EPS, 1.0 - EPS)
    u0 = hi * u[mask0]
    z[mask0] = mu[mask0] + ndtri(np.clip(u0, EPS, 1.0 - EPS))
    return z


def sample_local_scales(d_vals: np.ndarray, lam_vals: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    d_abs = np.maximum(np.abs(d_vals), 1e-6)
    mu_ig = lam_vals / d_abs
    shape = lam_vals ** 2
    omega = invgauss.rvs(mu=mu_ig / shape, scale=shape, random_state=rng)
    return 1.0 / np.maximum(omega, 1e-12)


def edge_weights(bundle: DataBundle, omega_cross: float) -> np.ndarray:
    return np.where(bundle.same_dept_edge, 1.0, omega_cross).astype(np.float64)


def lambda_mats(bundle: DataBundle, omega_cross: float) -> tuple[np.ndarray, np.ndarray]:
    lam_vals = edge_weights(bundle, omega_cross)
    lambda_b = lam_vals[:, None] * bundle.B
    bt_lam = bundle.B.T * lam_vals[None, :]
    return lambda_b, bt_lam


def reflect_scalar(x: float, lower: float, upper: float) -> float:
    width = upper - lower
    while x < lower or x > upper:
        if x < lower:
            x = lower + (lower - x)
        if x > upper:
            x = upper - (x - upper)
    if x <= lower:
        x = lower + 1e-12 * width
    if x >= upper:
        x = upper - 1e-12 * width
    return x


def _log_interval_mass(mean: float, sd: float, lo: float, hi: float) -> float:
    cdf_hi = ndtr((hi - mean) / sd)
    cdf_lo = ndtr((lo - mean) / sd)
    diff = max(cdf_hi - cdf_lo, 1e-300)
    return np.log(diff)


def sample_u_coordinate(
    theta_col: np.ndarray,
    u_col: np.ndarray,
    edge_idx: int,
    rho: float,
    btlam: np.ndarray,
    lambda_b_theta_val: float,
    tau_beta: float,
    rng: np.random.Generator,
) -> float:
    coeff = rho * btlam[:, edge_idx]
    base = theta_col + rho * (btlam @ u_col) - coeff * u_col[edge_idx]
    quad = np.dot(coeff, coeff) / (tau_beta ** 2)
    if quad <= 1e-14:
        return float(rng.uniform(-U_BOUND, U_BOUND))

    linear = -np.dot(base, coeff) / (tau_beta ** 2)
    gap_coef = ALPHA * rho * abs(lambda_b_theta_val)
    sd = 1.0 / np.sqrt(quad)

    mean_neg = (linear - gap_coef) / quad
    mean_pos = (linear + gap_coef) / quad
    log_mass_neg = 0.5 * quad * (mean_neg ** 2) + _log_interval_mass(mean_neg, sd, -U_BOUND, 0.0)
    log_mass_pos = 0.5 * quad * (mean_pos ** 2) + _log_interval_mass(mean_pos, sd, 0.0, U_BOUND)

    max_log = max(log_mass_neg, log_mass_pos)
    mass_neg = np.exp(log_mass_neg - max_log)
    mass_pos = np.exp(log_mass_pos - max_log)
    p_neg = mass_neg / (mass_neg + mass_pos)

    if rng.uniform() < p_neg:
        a = (-U_BOUND - mean_neg) / sd
        b = (0.0 - mean_neg) / sd
        return float(truncnorm.rvs(a, b, loc=mean_neg, scale=sd, random_state=rng))

    a = (0.0 - mean_pos) / sd
    b = (U_BOUND - mean_pos) / sd
    return float(truncnorm.rvs(a, b, loc=mean_pos, scale=sd, random_state=rng))


def sample_positive_normal(mean: float, sd: float, rng: np.random.Generator) -> float:
    a = (0.0 - mean) / sd
    u = rng.uniform(ndtr(a), 1.0)
    return mean + sd * ndtri(np.clip(u, EPS, 1.0 - EPS))


def theta_prior_mean(btlam: np.ndarray, rho: float, u: np.ndarray) -> np.ndarray:
    return -(rho * (btlam @ u))


def log_theta_prior(theta: np.ndarray, btlam: np.ndarray, rho: float, u: np.ndarray, tau_beta: float) -> float:
    mean = theta_prior_mean(btlam, rho, u)
    resid = theta - mean
    return -0.5 * np.sum(resid * resid) / (tau_beta ** 2)


def log_scale_prior(s: np.ndarray, rho: float, u: np.ndarray) -> float:
    lam = ALPHA * rho * (1.0 - np.abs(u))
    if np.any(lam <= 0.0):
        return -np.inf
    return np.sum(np.log(lam) - 0.5 * (lam ** 2) * s)


def log_u_marginal(
    theta_col: np.ndarray,
    u_col: np.ndarray,
    rho: float,
    btlam: np.ndarray,
    lambda_b_theta_col: np.ndarray,
    tau_beta: float,
) -> float:
    if np.any(np.abs(u_col) >= U_BOUND):
        return -np.inf
    mean = -(rho * (btlam @ u_col))
    resid = theta_col - mean
    gap = ALPHA * rho * np.sum((1.0 - np.abs(u_col)) * np.abs(lambda_b_theta_col))
    return -0.5 * np.dot(resid, resid) / (tau_beta ** 2) - gap


def log_rho_marginal(
    theta: np.ndarray,
    u: np.ndarray,
    rho: float,
    btlam: np.ndarray,
    lambda_b_theta: np.ndarray,
    tau_beta: float,
) -> float:
    if rho <= 0.0:
        return -np.inf
    return (
        log_theta_prior(theta, btlam, rho, u, tau_beta)
        - ALPHA * rho * np.sum((1.0 - np.abs(u)) * np.abs(lambda_b_theta))
        + invgamma.logpdf(rho, a=2.0, scale=1.0)
    )


def log_omega_marginal(theta: np.ndarray, u: np.ndarray, rho: float, bundle: DataBundle, omega_cross: float) -> float:
    if omega_cross <= 0.0 or omega_cross >= 1.0:
        return -np.inf
    lambda_b, btlam = lambda_mats(bundle, omega_cross)
    lambda_b_theta = lambda_b @ theta
    return (
        log_theta_prior(theta, btlam, rho, u, TAU_BETA)
        - ALPHA * rho * np.sum((1.0 - np.abs(u)) * np.abs(lambda_b_theta))
        + beta_dist.logpdf(omega_cross, a=OMEGA_A, b=OMEGA_B)
    )


def slice_sample_log_rho(
    rho_curr: float,
    log_target,
    rng: np.random.Generator,
    step: float = 0.5,
    max_steps_out: int = 50,
    max_shrink: int = 200,
) -> float:
    eta_curr = np.log(rho_curr)
    logy = log_target(rho_curr) - rng.exponential(1.0)

    u = rng.uniform()
    left = eta_curr - step * u
    right = left + step

    j = int(rng.integers(0, max_steps_out))
    k = max_steps_out - 1 - j

    while j > 0 and log_target(np.exp(left)) > logy:
        left -= step
        j -= 1
    while k > 0 and log_target(np.exp(right)) > logy:
        right += step
        k -= 1

    for _ in range(max_shrink):
        eta_prop = rng.uniform(left, right)
        rho_prop = np.exp(eta_prop)
        if log_target(rho_prop) >= logy:
            return float(rho_prop)
        if eta_prop < eta_curr:
            left = eta_prop
        else:
            right = eta_prop

    return float(rho_curr)


def slice_sample_unit_interval(
    x_curr: float,
    log_target,
    rng: np.random.Generator,
    step: float = 0.1,
    max_steps_out: int = 50,
    max_shrink: int = 200,
) -> float:
    x_curr = float(np.clip(x_curr, EPS, 1.0 - EPS))
    logy = log_target(x_curr) - rng.exponential(1.0)

    u = rng.uniform()
    left = max(EPS, x_curr - step * u)
    right = min(1.0 - EPS, left + step)

    j = int(rng.integers(0, max_steps_out))
    k = max_steps_out - 1 - j

    while j > 0 and left > EPS and log_target(left) > logy:
        left = max(EPS, left - step)
        j -= 1
    while k > 0 and right < 1.0 - EPS and log_target(right) > logy:
        right = min(1.0 - EPS, right + step)
        k -= 1

    for _ in range(max_shrink):
        x_prop = rng.uniform(left, right)
        if log_target(x_prop) >= logy:
            return float(x_prop)
        if x_prop < x_curr:
            left = x_prop
        else:
            right = x_prop

    return float(x_curr)


def sample_theta(
    theta: np.ndarray,
    z: np.ndarray,
    x: np.ndarray,
    gamma: np.ndarray,
    w: np.ndarray,
    h_idx: np.ndarray,
    u: np.ndarray,
    rho: float,
    s: np.ndarray,
    lambda_b: np.ndarray,
    btlam: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    t, c = z.shape
    p = x.shape[1]
    xb = x @ theta.T
    household = gamma[h_idx] @ w.T
    residual_base = z - household

    for k in range(p):
        xk = x[:, k]
        xb -= np.outer(xk, theta[:, k])
        residual_k = residual_base - xb
        precision = (xk @ xk) * np.eye(c)
        precision += np.eye(c) / (TAU_BETA ** 2)
        precision += lambda_b.T @ ((1.0 / np.maximum(s[:, k], 1e-12))[:, None] * lambda_b)

        mean_prior = theta_prior_mean(btlam, rho, u)[:, k]
        linear = residual_k.T @ xk + mean_prior / (TAU_BETA ** 2)
        chol = np.linalg.cholesky(precision)
        mean = np.linalg.solve(chol.T, np.linalg.solve(chol, linear))
        theta[:, k] = mean + np.linalg.solve(chol.T, rng.normal(size=c))
        xb += np.outer(xk, theta[:, k])
    return theta


def sample_gamma(z: np.ndarray, x_theta_t: np.ndarray, gamma: np.ndarray, w: np.ndarray, house_trip_indices: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    base = z - x_theta_t
    q = gamma.shape[1]
    for h, idx in enumerate(house_trip_indices):
        if idx.size == 0:
            continue
        g = gamma[h].copy()
        for r in range(q):
            current = g @ w.T
            other = current - g[r] * w[:, r]
            resid = base[idx] - other[None, :]
            linear = resid.sum(axis=0) @ w[:, r]
            precision = 1.0 + idx.size * np.dot(w[:, r], w[:, r])
            var = 1.0 / precision
            mean = var * linear
            g[r] = sample_positive_normal(mean, np.sqrt(var), rng)
        gamma[h] = g
    return gamma


def sample_w(z: np.ndarray, x_theta_t: np.ndarray, gamma: np.ndarray, h_idx: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    t, c = z.shape
    q = gamma.shape[1]
    w = np.empty((c, q), dtype=np.float64)
    precision = np.eye(q) / (TAU_W ** 2)
    for g in gamma:
        precision += np.outer(g, g)
    chol = np.linalg.cholesky(precision)
    residual = z - x_theta_t
    for j in range(c):
        linear = np.zeros(q, dtype=np.float64)
        for i in range(t):
            linear += gamma[h_idx[i]] * residual[i, j]
        mean = np.linalg.solve(chol.T, np.linalg.solve(chol, linear))
        w[j] = mean + np.linalg.solve(chol.T, rng.normal(size=q))
    return w


def run_sampler(bundle: DataBundle, warmup: int, samples: int, thin: int, sample_seed: int, output_path: Path) -> None:
    rng = np.random.default_rng(sample_seed)
    t, c = bundle.Y.shape
    p = bundle.X.shape[1]
    n_edges = bundle.B.shape[0]
    h = len(bundle.house_trip_indices)

    init_theta = np.zeros((c, p), dtype=np.float64)
    init_u = np.zeros((n_edges, p), dtype=np.float64)
    init_rho = 0.2
    init_omega = 0.5
    init_w = rng.normal(scale=0.1, size=(c, Q))
    init_gamma = np.full((h, Q), 0.5, dtype=np.float64)

    v11_cache = output_path.parent / "v11_posterior.npz"
    if v11_cache.exists():
        cached = np.load(v11_cache, allow_pickle=True)
        rho_chain = cached["rho"]
        u_chain = cached["u"]
        beta_chain = cached["beta"]
        init_rho = float(rho_chain[-1])
        if "omega_cross" in cached:
            init_omega = float(cached["omega_cross"][-1])
        init_u = np.array(u_chain[-1], dtype=np.float64)
        _, init_btlam = lambda_mats(bundle, init_omega)
        init_theta = np.array(beta_chain[-1] - init_btlam @ (init_rho * init_u), dtype=np.float64)
        if "W" in cached and cached["W"].shape[2] == Q:
            init_w = np.array(cached["W"][-1], dtype=np.float64)
        elif "W_raw" in cached and cached["W_raw"].shape[2] == Q:
            init_w = np.array(cached["W_raw"][-1], dtype=np.float64)
        if "gamma" in cached and cached["gamma"].shape[1] == h and cached["gamma"].shape[2] == Q:
            init_gamma = np.array(cached["gamma"][-1], dtype=np.float64)

    theta = init_theta
    u = np.clip(init_u, -0.5, 0.5)
    rho = max(init_rho, 0.05)
    omega_cross = float(np.clip(init_omega, EPS, 1.0 - EPS))
    w = init_w
    gamma = np.abs(init_gamma)
    mu = bundle.X @ theta.T + gamma[bundle.h_idx] @ w.T
    z = sample_truncated_probit_latent(bundle.Y, mu, rng)
    lambda_b, btlam = lambda_mats(bundle, omega_cross)
    d_vals = lambda_b @ theta
    lam = ALPHA * rho * (1.0 - np.abs(u))
    s = sample_local_scales(d_vals, lam, rng)

    total_iters = warmup + samples * thin
    theta_chain = np.empty((samples, c, p), dtype=np.float32)
    u_chain = np.empty((samples, n_edges, p), dtype=np.float32)
    rho_chain = np.empty(samples, dtype=np.float32)
    omega_chain = np.empty(samples, dtype=np.float32)
    w_chain = np.empty((samples, c, Q), dtype=np.float32)
    gamma_chain = np.empty((samples, h, Q), dtype=np.float32)
    beta_chain = np.empty((samples, c, p), dtype=np.float32)

    store_idx = 0

    for it in range(total_iters):
        mu = bundle.X @ theta.T + gamma[bundle.h_idx] @ w.T
        z = sample_truncated_probit_latent(bundle.Y, mu, rng)

        lambda_b, btlam = lambda_mats(bundle, omega_cross)
        d_vals = lambda_b @ theta
        lam = ALPHA * rho * (1.0 - np.abs(u))
        s = sample_local_scales(d_vals, lam, rng)

        theta = sample_theta(theta, z, bundle.X, gamma, w, bundle.h_idx, u, rho, s, lambda_b, btlam, rng)

        x_theta_t = bundle.X @ theta.T
        w = sample_w(z, x_theta_t, gamma, bundle.h_idx, rng)
        gamma = sample_gamma(z, x_theta_t, gamma, w, bundle.house_trip_indices, rng)
        lambda_b_theta = lambda_b @ theta

        for k in range(p):
            for e in range(n_edges):
                u[e, k] = sample_u_coordinate(
                    theta[:, k],
                    u[:, k],
                    e,
                    rho,
                    btlam,
                    lambda_b_theta[e, k],
                    TAU_BETA,
                    rng,
                )

        rho = slice_sample_log_rho(
            rho,
            lambda r: log_rho_marginal(theta, u, r, btlam, lambda_b_theta, TAU_BETA),
            rng,
        )
        omega_cross = slice_sample_unit_interval(
            omega_cross,
            lambda om: log_omega_marginal(theta, u, rho, bundle, om),
            rng,
        )

        if it < warmup and (it + 1) % 100 == 0:
            print(f"warmup {it + 1:4d} | rho={rho:.4f} | omega={omega_cross:.4f}")

        if it >= warmup and (it - warmup) % thin == 0:
            v = rho * u
            beta = theta + btlam @ v
            theta_chain[store_idx] = theta.astype(np.float32)
            u_chain[store_idx] = u.astype(np.float32)
            rho_chain[store_idx] = np.float32(rho)
            omega_chain[store_idx] = np.float32(omega_cross)
            w_chain[store_idx] = w.astype(np.float32)
            gamma_chain[store_idx] = gamma.astype(np.float32)
            beta_chain[store_idx] = beta.astype(np.float32)
            store_idx += 1
            if store_idx <= 10 or store_idx % 100 == 0 or store_idx == samples:
                print(f"stored {store_idx:4d}/{samples} | rho={rho:.4f} | omega={omega_cross:.4f}")

    omega_mean = float(omega_chain.mean())
    lambda_b_mean, btlam_mean = lambda_mats(bundle, omega_mean)

    np.savez_compressed(
        output_path,
        theta=theta_chain,
        beta=beta_chain,
        u=u_chain,
        rho=rho_chain,
        omega_cross=omega_chain,
        W=w_chain,
        gamma=gamma_chain,
        category_cols=np.array(bundle.category_cols),
        cov_names=np.array(bundle.cov_names),
        dept_list=np.array(bundle.dept_list),
        B=bundle.B.astype(np.float32),
        same_dept_edge=bundle.same_dept_edge.astype(np.int8),
        LambdaB=lambda_b_mean.astype(np.float32),
        BtLam=btlam_mean.astype(np.float32),
        X=bundle.X.astype(np.float32),
        Y=bundle.Y.astype(np.float32),
        h_idx=bundle.h_idx.astype(np.int32),
        warmup=np.array(warmup, dtype=np.int32),
        thin=np.array(thin, dtype=np.int32),
        alpha=np.array(ALPHA, dtype=np.float32),
        omega_beta_a=np.array(OMEGA_A, dtype=np.float32),
        omega_beta_b=np.array(OMEGA_B, dtype=np.float32),
        tau_beta=np.array(TAU_BETA, dtype=np.float32),
        tau_W=np.array(TAU_W, dtype=np.float32),
    )
    print(f"saved chain to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Probit synthetic panel sampler with Albert-Chib and theta Gibbs updates.")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_N_TRIPS)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--samples", type=int, default=1900)
    parser.add_argument("--thin", type=int, default=5)
    parser.add_argument("--sample-seed", type=int, default=RNG_SEED)
    parser.add_argument("--data", type=str, default="synthetic_data/synthetic_panel_data.npz")
    parser.add_argument("--output", type=str, default="gap_shrinkage_synth_posterior.npz")
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    data_path = base / args.data
    bundle = load_bundle_npz(data_path) if data_path.exists() else ensure_default_bundle(data_path, n_trips=args.sample_size, seed=args.sample_seed)
    print(
        f"data ready | T={bundle.Y.shape[0]} | C={bundle.Y.shape[1]} | "
        f"P={bundle.X.shape[1]} | H={len(bundle.house_trip_indices)} | E={bundle.B.shape[0]}"
    )
    run_sampler(
        bundle=bundle,
        warmup=args.warmup,
        samples=args.samples,
        thin=args.thin,
        sample_seed=args.sample_seed,
        output_path=base / args.output,
    )


if __name__ == "__main__":
    main()
