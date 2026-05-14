from __future__ import annotations

import argparse
from pathlib import Path

from synthetic_panel import DEFAULT_N_TRIPS, DataBundle, ensure_default_bundle, load_bundle_npz

import numpy as np
from scipy.special import ndtr, ndtri

TAU_BETA = 10.0
TAU_W = 1.0
Q = 5
RNG_SEED = 42
EPS = 1e-8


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


def sample_positive_normal(mean: float, sd: float, rng: np.random.Generator) -> float:
    a = (0.0 - mean) / sd
    u = rng.uniform(ndtr(a), 1.0)
    return mean + sd * ndtri(np.clip(u, EPS, 1.0 - EPS))


def sample_theta(
    theta: np.ndarray,
    z: np.ndarray,
    x: np.ndarray,
    gamma: np.ndarray,
    w: np.ndarray,
    h_idx: np.ndarray,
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
        linear = residual_k.T @ xk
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
    _, c = bundle.Y.shape
    p = bundle.X.shape[1]
    h = len(bundle.house_trip_indices)

    init_theta = np.zeros((c, p), dtype=np.float64)
    init_w = rng.normal(scale=0.1, size=(c, Q))
    init_gamma = np.full((h, Q), 0.5, dtype=np.float64)

    warm_start_cache = output_path.parent / "v12_probit_ig21_d5_w1000_s10000_t1_posterior.npz"
    if warm_start_cache.exists():
        cached = np.load(warm_start_cache, allow_pickle=True)
        if "theta" in cached:
            init_theta = np.array(cached["theta"][-1], dtype=np.float64)
        if "W" in cached and cached["W"].shape[2] == Q:
            init_w = np.array(cached["W"][-1], dtype=np.float64)
        if "gamma" in cached and cached["gamma"].shape[1] == h and cached["gamma"].shape[2] == Q:
            init_gamma = np.array(cached["gamma"][-1], dtype=np.float64)

    theta = init_theta
    w = init_w
    gamma = np.abs(init_gamma)
    mu = bundle.X @ theta.T + gamma[bundle.h_idx] @ w.T
    z = sample_truncated_probit_latent(bundle.Y, mu, rng)

    total_iters = warmup + samples * thin
    theta_chain = np.empty((samples, c, p), dtype=np.float32)
    w_chain = np.empty((samples, c, Q), dtype=np.float32)
    gamma_chain = np.empty((samples, h, Q), dtype=np.float32)

    store_idx = 0

    for it in range(total_iters):
        mu = bundle.X @ theta.T + gamma[bundle.h_idx] @ w.T
        z = sample_truncated_probit_latent(bundle.Y, mu, rng)
        theta = sample_theta(theta, z, bundle.X, gamma, w, bundle.h_idx, rng)

        x_theta_t = bundle.X @ theta.T
        w = sample_w(z, x_theta_t, gamma, bundle.h_idx, rng)
        gamma = sample_gamma(z, x_theta_t, gamma, w, bundle.house_trip_indices, rng)

        if it < warmup and (it + 1) % 100 == 0:
            print(f"warmup {it + 1:4d}")

        if it >= warmup and (it - warmup) % thin == 0:
            theta_chain[store_idx] = theta.astype(np.float32)
            w_chain[store_idx] = w.astype(np.float32)
            gamma_chain[store_idx] = gamma.astype(np.float32)
            store_idx += 1
            print(f"stored {store_idx:4d}/{samples}")

    np.savez_compressed(
        output_path,
        theta=theta_chain,
        W=w_chain,
        gamma=gamma_chain,
        category_cols=np.array(bundle.category_cols),
        cov_names=np.array(bundle.cov_names),
        dept_list=np.array(bundle.dept_list),
        LambdaB=bundle.LambdaB.astype(np.float32),
        BtLam=bundle.BtLam.astype(np.float32),
        X=bundle.X.astype(np.float32),
        Y=bundle.Y.astype(np.float32),
        h_idx=bundle.h_idx.astype(np.int32),
        warmup=np.array(warmup, dtype=np.int32),
        thin=np.array(thin, dtype=np.int32),
        tau_beta=np.array(TAU_BETA, dtype=np.float32),
        tau_W=np.array(TAU_W, dtype=np.float32),
    )
    print(f"saved chain to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Probit synthetic panel sampler with independent Gaussian prior on theta.")
    parser.add_argument("--sample-size", type=int, default=DEFAULT_N_TRIPS)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--thin", type=int, default=1)
    parser.add_argument("--sample-seed", type=int, default=RNG_SEED)
    parser.add_argument("--data", type=str, default="synthetic_data/synthetic_panel_data.npz")
    parser.add_argument("--output", type=str, default="normal_synth_posterior.npz")
    args = parser.parse_args()

    base = Path(__file__).resolve().parent
    data_path = base / args.data
    bundle = load_bundle_npz(data_path) if data_path.exists() else ensure_default_bundle(data_path, n_trips=args.sample_size, seed=args.sample_seed)
    print(
        f"data ready | T={bundle.Y.shape[0]} | C={bundle.Y.shape[1]} | "
        f"P={bundle.X.shape[1]} | H={len(bundle.house_trip_indices)} | E={bundle.LambdaB.shape[0]}"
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
