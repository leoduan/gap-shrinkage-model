#!/usr/bin/env python
"""
sim_nuclear_l1_comparator.py — Proximal-mapping comparator for gap-shrinkage

Model:
    β  ~ N(0, 10² I)                                   [prior on proximal input]
    θ  = prox_{λ₁‖·‖_*+λ₂‖·‖₁}(β)   via ADMM          [deterministic mapping]
    Y_s | θ, σ² ~ N(θ, σ²I)  iid,  s=1…S              [S replicated observations]
    σ² ~ InverseGamma(5, 0.5)
    λ₁ ~ Exp(p1*p2) × exp(p1*p2·log λ₁)               [prior + Jacobian]
    λ₂ ~ Exp(2·p1*p2) × exp(p1*p2·log λ₂)

With S iid observations the likelihood depends only on the sample mean Ȳ:
    ∑_s log N(Y_s|θ,σ²) ∝ log N(Ȳ|θ, σ²/S)
so we pass Ȳ to the model with effective variance σ²/S.

Gradient ∂θ/∂β via envelope theorem (implicit differentiation at ADMM fixed point):
    J_prox is self-adjoint, so  J_prox^T · g = J_prox · g
                                             ≈ (prox(β + ε g) − prox(β)) / ε
One extra ADMM call per backward step; no unrolling of ADMM iterations.

Run:  mamba run -n leo python sim_nuclear_l1_comparator.py
"""

import os
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, BarkerMH, init_to_value
import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

SIMS_DIR  = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(SIMS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Hyperparameters (same as gap-shrinkage script)
# ─────────────────────────────────────────────────────────────────────────────
p1, p2 = 50, 40
lam1   = 1.0
lam2   = 0.5
sigma  = 0.3
S      = 100    # number of iid replicates
alpha  = 1000   # kept for reference; not used in this model
RANK   = 5

# ─────────────────────────────────────────────────────────────────────────────
# ADMM helpers (numpy)
# ─────────────────────────────────────────────────────────────────────────────
def svd_soft(M, tau):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ np.diag(np.maximum(s - tau, 0.0)) @ Vt

def soft(M, tau):
    return np.sign(M) * np.maximum(np.abs(M) - tau, 0.0)

def admm_solve(beta, lam1_val, lam2_val, rho=1.0, max_iter=5000, tol=1e-8):
    """min_θ ½‖θ−β‖² + λ₁‖θ‖_* + λ₂‖θ‖₁  via ADMM."""
    theta = beta.copy();  x = theta.copy();  u = np.zeros_like(beta)
    for _ in range(max_iter):
        theta  = svd_soft((beta + rho * (x - u)) / (1. + rho), lam1_val / (1. + rho))
        x      = soft(theta + u, lam2_val / rho)
        u     += theta - x
        if np.linalg.norm(theta - x, 'fro') < tol:
            break
    return theta

# ─────────────────────────────────────────────────────────────────────────────
# True θ₀ and noisy Y (same as gap-shrinkage script)
# ─────────────────────────────────────────────────────────────────────────────
rng    = np.random.default_rng(42)
theta0 = np.zeros((p1, p2))
for rs, cs, amp in [(slice(0, 5), slice(0, 5), 10.0),
                    (slice(15, 20), slice(13, 18), 7.0),
                    (slice(30, 35), slice(26, 31), 4.0)]:
    u = rng.standard_normal(5);  u /= np.linalg.norm(u)
    v = rng.standard_normal(5);  v /= np.linalg.norm(v)
    theta0[rs, cs] = amp * np.outer(u, v)

sv0 = np.linalg.svd(theta0, compute_uv=False)
print(f"True θ₀:  eff. rank={int((sv0>1e-3).sum())},  "
      f"sparsity={float((np.abs(theta0)<1e-4).mean()):.1%},  "
      f"‖θ₀‖_F={np.linalg.norm(theta0,'fro'):.3f}")

# S iid replicates; likelihood depends only on sample mean Ȳ
Y_all  = theta0[None] + sigma * rng.standard_normal((S, p1, p2))   # (S, p1, p2)
Y_bar  = Y_all.mean(axis=0)                                         # (p1, p2)
Y_jax  = jnp.array(Y_bar)
sigma_eff = sigma / np.sqrt(S)   # effective noise std of Ȳ
print(f"Replicates: S={S},  σ={sigma},  σ_eff=σ/√S={sigma_eff:.4f},  "
      f"SNR_eff={np.linalg.norm(theta0,'fro')/sigma_eff:.1f}")
print(f"‖Ȳ − θ₀‖_F = {np.linalg.norm(Y_bar - theta0,'fro'):.4f}")

# ADMM reference on sample mean
theta_admm = admm_solve(Y_bar, lam1, lam2)
sv_admm    = np.linalg.svd(theta_admm, compute_uv=False)
print(f"ADMM(Ȳ):  eff. rank={int((sv_admm>1e-3).sum())},  "
      f"sparsity={float((np.abs(theta_admm)<1e-3).mean()):.1%},  "
      f"‖ADMM(Ȳ)−θ₀‖_F={np.linalg.norm(theta_admm-theta0,'fro'):.4f}")
print()

# ─────────────────────────────────────────────────────────────────────────────
# JAX proximal mapping with custom VJP via envelope theorem
#
# Forward:  θ = admm_prox(β, λ₁, λ₂)  via numpy ADMM
# Backward: given cotangent g = ∂L/∂θ, return ∂L/∂β = J_prox^T · g
#
# Envelope theorem: J_prox is self-adjoint (prox of convex g is firmly
# nonexpansive, Jacobian is symmetric PSD), so
#   J_prox^T · g = J_prox · g ≈ (prox(β+εg) − prox(β)) / ε
#
# Also compute ∂L/∂λ₁ and ∂L/∂λ₂ via one-sided finite differences.
# ─────────────────────────────────────────────────────────────────────────────
_FD_EPS = 1e-4   # finite-difference step for envelope theorem VJP

def _admm_fwd_callback(beta_np, lam1_np, lam2_np):
    return admm_solve(beta_np, float(lam1_np), float(lam2_np))

def _admm_bwd_beta_callback(beta_np, theta_np, lam1_np, lam2_np, g_np):
    """Envelope-theorem VJP: J_prox · g ≈ (prox(β+εg) − θ) / ε."""
    theta_pert = admm_solve(beta_np + _FD_EPS * g_np,
                            float(lam1_np), float(lam2_np))
    return (theta_pert - theta_np) / _FD_EPS

def _admm_bwd_lam1_callback(beta_np, theta_np, lam1_np, lam2_np, g_np):
    """∂L/∂λ₁ = ⟨(prox(β,λ₁+ε,λ₂)−θ)/ε,  g⟩."""
    theta_pert = admm_solve(beta_np, float(lam1_np) + _FD_EPS, float(lam2_np))
    return np.array(np.sum((theta_pert - theta_np) / _FD_EPS * g_np))

def _admm_bwd_lam2_callback(beta_np, theta_np, lam1_np, lam2_np, g_np):
    """∂L/∂λ₂ = ⟨(prox(β,λ₁,λ₂+ε)−θ)/ε,  g⟩."""
    theta_pert = admm_solve(beta_np, float(lam1_np), float(lam2_np) + _FD_EPS)
    return np.array(np.sum((theta_pert - theta_np) / _FD_EPS * g_np))


@jax.custom_vjp
def admm_prox(beta, lam1, lam2):
    """Proximal mapping θ = prox_{λ₁‖·‖_*+λ₂‖·‖₁}(β) with envelope-theorem gradient."""
    return jax.pure_callback(
        _admm_fwd_callback,
        jax.ShapeDtypeStruct(beta.shape, beta.dtype),
        beta, lam1, lam2,
    )

def _admm_prox_fwd(beta, lam1, lam2):
    theta = admm_prox(beta, lam1, lam2)
    return theta, (beta, theta, lam1, lam2)

def _admm_prox_bwd(res, g):
    beta, theta, lam1, lam2 = res

    # ∂L/∂β  (main term — one extra ADMM call)
    g_beta = jax.pure_callback(
        _admm_bwd_beta_callback,
        jax.ShapeDtypeStruct(beta.shape, beta.dtype),
        beta, theta, lam1, lam2, g,
    )

    # ∂L/∂λ₁  (scalar)
    g_lam1 = jax.pure_callback(
        _admm_bwd_lam1_callback,
        jax.ShapeDtypeStruct(lam1.shape, lam1.dtype),
        beta, theta, lam1, lam2, g,
    )

    # ∂L/∂λ₂  (scalar)
    g_lam2 = jax.pure_callback(
        _admm_bwd_lam2_callback,
        jax.ShapeDtypeStruct(lam2.shape, lam2.dtype),
        beta, theta, lam1, lam2, g,
    )

    return g_beta, g_lam1, g_lam2

admm_prox.defvjp(_admm_prox_fwd, _admm_prox_bwd)


# ─────────────────────────────────────────────────────────────────────────────
# NumPyro model
# ─────────────────────────────────────────────────────────────────────────────
def model(Y_bar, S, rank):
    p1, p2 = Y_bar.shape

    # Priors on λ with Jacobian
    lam1 = numpyro.sample("lam1", dist.Exponential(float(p1 * p2)))
    lam2 = numpyro.sample("lam2", dist.Exponential(float(2 * p1 * p2)))
    numpyro.factor("lam1_jac", p1 * p2 * jnp.log(lam1))
    numpyro.factor("lam2_jac", p1 * p2 * jnp.log(lam2))

    # Per-observation noise variance
    sigma2 = numpyro.sample("sigma2", dist.InverseGamma(5., 0.5))

    # β: proximal input
    beta = numpyro.sample("beta", dist.Normal(0., 10.).expand([p1, p2]).to_event(2))

    # θ = prox(β) via ADMM with envelope-theorem gradient
    theta = admm_prox(beta, lam1, lam2)
    numpyro.deterministic("theta", theta)

    # Likelihood: S iid observations → sufficient statistic is Ȳ ~ N(θ, σ²/S)
    numpyro.sample("Y_obs",
                   dist.Normal(theta, jnp.sqrt(sigma2 / S)).to_event(2),
                   obs=Y_bar)


# ─────────────────────────────────────────────────────────────────────────────
# Initialization: β = Y  →  θ = prox(Y) = ADMM(Y) exactly
# ─────────────────────────────────────────────────────────────────────────────
N_WARMUP, N_SAMP = 5000, 3000

init_vals = {
    "lam1":   jnp.array(lam1),
    "lam2":   jnp.array(lam2),
    "sigma2": jnp.array(sigma ** 2),
    "beta":   jnp.array(Y_bar),   # prox(Ȳ) = ADMM(Ȳ) exactly
}

print(f"BarkerMH comparator (S={S} replicates, init: β=Ȳ → θ=ADMM(Ȳ)) …")
kernel = BarkerMH(model, init_strategy=init_to_value(values=init_vals))
mcmc   = MCMC(kernel, num_warmup=N_WARMUP, num_samples=N_SAMP, progress_bar=True)
mcmc.run(jax.random.PRNGKey(0), Y_jax, S, RANK)

samps        = mcmc.get_samples(group_by_chain=False)
theta_samps  = np.array(samps["theta"])
beta_samps   = np.array(samps["beta"])
lam1_samps   = np.array(samps["lam1"])
lam2_samps   = np.array(samps["lam2"])
sigma2_samps = np.array(samps["sigma2"])
theta_mean   = theta_samps.mean(axis=0)

sv_mean  = np.linalg.svd(theta_mean, compute_uv=False)
err_gs   = np.linalg.norm(theta_mean  - theta0, 'fro')
err_admm = np.linalg.norm(theta_admm  - theta0, 'fro')
print(f"\n  ‖ADMM(Ȳ) − θ₀‖_F      = {err_admm:.4f}")
print(f"  ‖E[θ|Y] − θ₀‖_F       = {err_gs:.4f}")
print(f"  E[θ|Y]: eff. rank={int((sv_mean>1e-3).sum())},  "
      f"sparsity={float((np.abs(theta_mean)<1e-3).mean()):.1%}")
print(f"  λ₁: mean={lam1_samps.mean():.3f}, std={lam1_samps.std():.3f}  (ref={lam1})")
print(f"  λ₂: mean={lam2_samps.mean():.3f}, std={lam2_samps.std():.3f}  (ref={lam2})")
print(f"  σ²: mean={sigma2_samps.mean():.4f}, std={sigma2_samps.std():.4f}  "
      f"(true={sigma**2:.4f})")

# ─────────────────────────────────────────────────────────────────────────────
# ESS diagnostics
# ─────────────────────────────────────────────────────────────────────────────
idata = az.from_numpyro(mcmc)
ess   = az.ess(idata)

print(f"\n--- ESS ({N_SAMP} samples) ---")
print(f"  lam1:   {float(ess['lam1'].values):.1f}")
print(f"  lam2:   {float(ess['lam2'].values):.1f}")
print(f"  sigma2: {float(ess['sigma2'].values):.1f}")
theta_ess = np.array(ess['theta'].values)
print(f"  theta:  min={theta_ess.min():.1f},  median={np.median(theta_ess):.1f},  "
      f"max={theta_ess.max():.1f}")

# ─────────────────────────────────────────────────────────────────────────────
# Trace / ACF diagnostics
# ─────────────────────────────────────────────────────────────────────────────
ri, ci = 2, 2
scalar_chains = {
    r"$\lambda_1$":      lam1_samps,
    r"$\lambda_2$":      lam2_samps,
    r"$\sigma^2$":       sigma2_samps,
    r"$\theta_{2,2}$":   theta_samps[:, ri, ci],
}

nlags = min(100, N_SAMP // 2)
fig, axes = plt.subplots(len(scalar_chains), 3, figsize=(14, 3 * len(scalar_chains)))
for row, (name, chain) in enumerate(scalar_chains.items()):
    ax_tr, ax_rm, ax_ac = axes[row]
    ax_tr.plot(chain, lw=0.4, color="#2196F3", alpha=0.8)
    ax_tr.set_ylabel(name, fontsize=10)
    ax_tr.spines[["top","right"]].set_visible(False)
    if row == 0: ax_tr.set_title("Trace", fontsize=11)

    ax_rm.plot(np.cumsum(chain) / np.arange(1, len(chain)+1), lw=0.8, color="#E91E63")
    ax_rm.axhline(chain.mean(), color="black", lw=0.8, ls="--")
    ax_rm.spines[["top","right"]].set_visible(False)
    if row == 0: ax_rm.set_title("Running mean", fontsize=11)

    acf = np.array([1.0] + [np.corrcoef(chain[:-k], chain[k:])[0,1]
                             for k in range(1, nlags+1)])
    ax_ac.bar(range(nlags+1), acf, width=1.0, color="#4CAF50", alpha=0.7)
    ax_ac.axhline(0, color="black", lw=0.6)
    ax_ac.axhline( 1.96/np.sqrt(N_SAMP), color="red", lw=0.8, ls="--")
    ax_ac.axhline(-1.96/np.sqrt(N_SAMP), color="red", lw=0.8, ls="--")
    ax_ac.set_ylim(-0.2, 1.05)
    ax_ac.spines[["top","right"]].set_visible(False)
    if row == 0: ax_ac.set_title("ACF", fontsize=11)

    if row == len(scalar_chains)-1:
        for ax in (ax_tr, ax_rm, ax_ac):
            ax.set_xlabel("iteration", fontsize=9)

fig.suptitle("Diagnostics — comparator (proximal mapping, BarkerMH)", fontsize=12)
fig.tight_layout()
out_diag = os.path.join(PLOTS_DIR, "sim_nuclear_l1_comparator_diag.pdf")
fig.savefig(out_diag, bbox_inches="tight")
fig.savefig(out_diag.replace(".pdf",".png"), dpi=150, bbox_inches="tight")
print(f"\nSaved {out_diag}")
plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
# Heatmap: θ₀, Y, ADMM(Y), E[θ|Y]
# ─────────────────────────────────────────────────────────────────────────────
vmax   = max(np.abs(theta0).max(), np.abs(Y_np).max())
labels = [r"True $\theta_0$", r"Sample mean $\bar{Y}$", r"ADMM$(\bar{Y})$",
          r"Comparator $\mathrm{E}[\theta\mid Y_{1:S}]$"]
mats   = [theta0, Y_bar, theta_admm, theta_mean]
fig2, axes2 = plt.subplots(1, 4, figsize=(18, 5))
for ax, mat, title in zip(axes2, mats, labels):
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_title(title, fontsize=12)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.spines[["top","right"]].set_visible(False)
fig2.suptitle(
    rf"Proximal-mapping comparator  ($S={S}$ replicates,  "
    rf"$\hat\lambda_1={lam1_samps.mean():.2f},\;"
    rf"\hat\lambda_2={lam2_samps.mean():.2f},\;\sigma={sigma}$)", fontsize=12)
fig2.tight_layout()
out2 = os.path.join(PLOTS_DIR, "sim_nuclear_l1_comparator_heatmap.pdf")
fig2.savefig(out2, bbox_inches="tight")
fig2.savefig(out2.replace(".pdf",".png"), dpi=150, bbox_inches="tight")
print(f"Saved {out2}")
plt.close(fig2)
