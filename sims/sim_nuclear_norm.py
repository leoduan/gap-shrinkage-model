#!/usr/bin/env python
"""
sim_nuclear_norm.py  —  Nuclear-norm proximal gap-shrinkage (standalone, not in paper)

Primal proximal problem (fixed Y):
    X* = argmin_X  P(X) := 0.5 * ||Y - X||_F^2 + lam * ||X||_*

Dual:
    D(Z) = <Z, Y> - 0.5 * ||Z||_F^2,   s.t.  ||Z||_op <= lam

Gap (>= 0):
    G(X, Z) = P(X) - D(Z)
             = 0.5 * ||Y - X - Z||_F^2 + lam * ||X||_* - <Z, X>

Analytical solution: singular-value soft-thresholding of Y.

Gap-shrinkage joint prior:
    pi(X, Z) ∝ exp(-alpha * G(X, Z)) * 1[||Z||_op <= lam]

The hard constraint on Z is enforced as a soft penalty beta*(max(||Z||_op - lam, 0))^2
so that NUTS can differentiate through the target.

Samplers (both via NumPyro NUTS):
  model_marginal : targets pi(X) ∝ exp(-alpha/2 ||X-Y||_F^2 - alpha*lam*||X||_*)
  model_joint    : targets pi(X,Z) jointly with soft constraint on Z

Run with:  mamba run -n leo python sim_nuclear_norm.py
"""

import os
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, BarkerMH
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

SIMS_DIR  = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(SIMS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Model quantities
# ─────────────────────────────────────────────────────────────────────────────
def nuclear_norm(X):
    return jnp.linalg.svd(X, compute_uv=False).sum()


def op_norm(Z):
    return jnp.linalg.svd(Z, compute_uv=False).max()


def gap_fn(X, Z, Y, lam):
    return (0.5 * jnp.sum((Y - X - Z) ** 2)
            + lam * nuclear_norm(X)
            - jnp.sum(Z * X))


# ─────────────────────────────────────────────────────────────────────────────
# NumPyro models
# ─────────────────────────────────────────────────────────────────────────────
def model_marginal(Y, lam, alpha, rank=None):
    """
    Marginal model for X = A B^T.
    Nuclear norm replaced by variational form: ||X||_* <= (||A||_F^2 + ||B||_F^2) / 2.
    Target: pi(A,B) ∝ exp(-alpha/2 ||AB^T - Y||_F^2 - alpha*lam/2*(||A||_F^2+||B||_F^2))
    """
    p, m = Y.shape
    r = min(p, m) if rank is None else rank
    A = numpyro.sample("A", dist.Normal(jnp.zeros((p, r)), jnp.ones((p, r))).to_event(2))
    B = numpyro.sample("B", dist.Normal(jnp.zeros((m, r)), jnp.ones((m, r))).to_event(2))
    X = A @ B.T
    numpyro.deterministic("X", X)
    log_p = (-0.5 * alpha * jnp.sum((X - Y) ** 2)
             - 0.5 * alpha * lam * (jnp.sum(A ** 2) + jnp.sum(B ** 2)))
    numpyro.factor("log_p", log_p)


def model_joint(Y, lam, alpha, rank=None):
    """
    Joint model: X = A B^T, Z reparameterised to satisfy ||Z||_op <= lam.
    Nuclear norm in gap replaced by variational form (||A||_F^2 + ||B||_F^2) / 2.
    """
    p, m = Y.shape
    r = min(p, m) if rank is None else rank
    A     = numpyro.sample("A",     dist.Normal(jnp.zeros((p, r)), jnp.ones((p, r))).to_event(2))
    B     = numpyro.sample("B",     dist.Normal(jnp.zeros((m, r)), jnp.ones((m, r))).to_event(2))
    Z_raw = numpyro.sample("Z_raw", dist.Normal(jnp.zeros((p, m)), jnp.ones((p, m))).to_event(2))
    r_raw = numpyro.sample("r_raw", dist.Normal(0., 1.))
    X = A @ B.T
    r_z = lam * jax.nn.sigmoid(r_raw)
    Z   = Z_raw / op_norm(Z_raw) * r_z      # ||Z||_op = r_z <= lam
    numpyro.deterministic("X", X)
    numpyro.deterministic("Z", Z)
    # Gap with variational nuclear norm: replace lam*||X||_* with lam/2*(||A||^2+||B||^2)
    gap_var = (0.5 * jnp.sum((Y - X - Z) ** 2)
               + 0.5 * lam * (jnp.sum(A ** 2) + jnp.sum(B ** 2))
               - jnp.sum(Z * X))
    numpyro.factor("log_p", -alpha * gap_var)


# ─────────────────────────────────────────────────────────────────────────────
# Numpy helpers (analytical reference)
# ─────────────────────────────────────────────────────────────────────────────
def analytical_prox(Y, lam):
    U, S, Vt = np.linalg.svd(Y, full_matrices=False)
    return U @ np.diag(np.maximum(S - lam, 0.0)) @ Vt


def project_op_ball_np(Z, lam):
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    return U @ np.diag(np.minimum(S, lam)) @ Vt


def gap_np(X, Z, Y, lam):
    nn = float(np.linalg.svd(X, compute_uv=False).sum())
    return float(0.5 * np.sum((Y - X - Z) ** 2) + lam * nn - np.sum(Z * X))


# ─────────────────────────────────────────────────────────────────────────────
# Experiment
# ─────────────────────────────────────────────────────────────────────────────
Y_np = np.random.default_rng(42).standard_normal((6, 4))
Y    = jnp.array(Y_np)
lam  = 1.0
alpha = 1000

X_star = analytical_prox(Y_np, lam)
Z_star = project_op_ball_np(Y_np - X_star, lam)

print("=" * 60)
print(f"Y  singular values : {np.linalg.svd(Y_np, compute_uv=False).round(4)}")
print(f"X* singular values : {np.linalg.svd(X_star, compute_uv=False).round(4)}")
print(f"Nuclear norm X*    : {np.linalg.svd(X_star, compute_uv=False).sum():.4f}")
print(f"Gap at (X*, Z*)    : {gap_np(X_star, Z_star, Y_np, lam):.2e}  (should be ~0)")
print()

N_WARMUP = 5000
N_SAMP   = 3000

print(f"{'model':>18}  {'||E[X]-X*||_F':>14}  {'gap(E[X],Z*)':>14}")
print("-" * 52)

# Marginal model
kernel = BarkerMH(model_marginal)
mcmc   = MCMC(kernel, num_warmup=N_WARMUP, num_samples=N_SAMP, progress_bar=False)
mcmc.run(jax.random.PRNGKey(1), Y, lam, alpha)
samps_d  = np.array(mcmc.get_samples(group_by_chain=False)["X"])   # (N_SAMP, p, m)
mean_d   = samps_d.mean(axis=0)
err_d    = float(np.linalg.norm(mean_d - X_star, "fro"))
gap_d    = gap_np(mean_d, Z_star, Y_np, lam)
print(f"{'marginal':>18}  {err_d:>14.6f}  {gap_d:>14.6f}")

# Joint model
kernel = BarkerMH(model_joint)
mcmc   = MCMC(kernel, num_warmup=N_WARMUP, num_samples=N_SAMP, progress_bar=False)
mcmc.run(jax.random.PRNGKey(1), Y, lam, alpha)
samps   = mcmc.get_samples(group_by_chain=False)
samps_x = np.array(samps["X"])
samps_z = np.array(samps["Z"])
mean_gs = samps_x.mean(axis=0)
err_gs  = float(np.linalg.norm(mean_gs - X_star, "fro"))
gap_gs  = gap_np(mean_gs, Z_star, Y_np, lam)
op_z    = float(np.array([np.linalg.svd(z, compute_uv=False).max() for z in samps_z]).mean())
print(f"{'joint (reparam)':>18}  {err_gs:>14.6f}  {gap_gs:>14.6f}  "
      f"(mean ||Z||_op={op_z:.3f}, lam={lam})")

# ─────────────────────────────────────────────────────────────────────────────
# Plot: posterior singular values vs analytical
# ─────────────────────────────────────────────────────────────────────────────
sv_star = np.linalg.svd(X_star, compute_uv=False)
k = len(sv_star)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, samps, label, color in zip(
        axes,
        [samps_d, samps_x],
        ["Marginal (BarkerMH)", "Joint gap-shrink reparam (BarkerMH)"],
        ["#4CAF50", "#E91E63"]):
    sv_s = np.array([np.linalg.svd(x, compute_uv=False) for x in samps])
    ax.boxplot(sv_s, positions=np.arange(1, k + 1), patch_artist=True,
               widths=0.5, showfliers=False,
               medianprops=dict(color="black", linewidth=1.5),
               boxprops=dict(facecolor=color, alpha=0.6),
               whiskerprops=dict(linewidth=0.8), capprops=dict(linewidth=0.8))
    ax.scatter(np.arange(1, k + 1), sv_star, color="crimson", zorder=5,
               s=100, marker="*", label="analytical $X^*$")
    ax.set_title(f"{label}  ($\\alpha={alpha}$)", fontsize=12)
    ax.set_xlabel("singular value index", fontsize=11)
    ax.set_ylabel("singular value", fontsize=11)
    ax.set_xticks(np.arange(1, k + 1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=10)

fig.suptitle(
    f"Posterior singular values vs. analytical $X^*$  "
    f"($p=6, m=4, \\lambda={lam}, \\alpha={alpha}$)", fontsize=12)
fig.tight_layout()
out = os.path.join(PLOTS_DIR, "sim_nuclear_norm_sv.pdf")
fig.savefig(out, bbox_inches="tight")
fig.savefig(out.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"\nsaved {out}")
plt.close(fig)
