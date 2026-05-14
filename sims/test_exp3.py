from jax import config
config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.nn as jnn
import numpyro
import numpyro.distributions as dist
import numpyro.infer as infer
from jax import random
import numpy as np

def sorted_simplex(v):
    d = jnn.softplus(v)
    p = d.shape[0]
    weights = jnp.arange(p, 0, -1, dtype=d.dtype)
    norm = jnp.dot(weights, d)
    d = d / norm
    return jnp.cumsum(d)

# sanity check
v = jnp.zeros(10)
th = sorted_simplex(v)
print(f"sorted_simplex sanity: sum={float(th.sum()):.8f}, monotone={bool(jnp.all(jnp.diff(th)>=0))}, dtype={th.dtype}")

def model(counts, n_obs, alpha):
    p = counts.shape[0]
    b_raw = numpyro.sample("b_raw", dist.Normal(jnp.zeros(p), jnp.ones(p)))
    beta = jnn.softmax(b_raw)
    t_raw = numpyro.sample("t_raw", dist.Normal(jnp.zeros(p), jnp.ones(p)))
    theta = sorted_simplex(t_raw)
    lam_inner = numpyro.sample("lam_inner", dist.HalfNormal(jnp.ones(p - 1)))
    lam = jnp.concatenate([jnp.array([0.0]), lam_inner, jnp.array([0.0])])
    u = jnp.diff(lam)
    kl_term = jnp.sum(theta * jnp.log((theta + 1e-15) / (beta + 1e-15)))
    log_term = jnp.log(jnp.dot(beta, jnp.exp(-u)) + 1e-15)
    gap = kl_term + log_term
    numpyro.factor("gap_penalty", -alpha * gap)
    numpyro.sample("counts", dist.Multinomial(total_count=n_obs, probs=theta), obs=counts)

rng = np.random.default_rng(0)
theta0 = np.sort(rng.dirichlet(np.ones(10)))
counts = jnp.array(rng.multinomial(50, theta0), dtype=jnp.float64)
n_obs = int(counts.sum())   # static int, computed outside model
print(f"counts dtype={counts.dtype}  n_obs={n_obs}")

kernel = infer.NUTS(model)
mcmc = infer.MCMC(kernel, num_warmup=50, num_samples=100, num_chains=1, progress_bar=False)
mcmc.run(random.PRNGKey(1), counts=counts, alpha=10.0, n_obs=n_obs)
print("SUCCESS")
