#!/usr/bin/env python
"""
sim_nuclear_l1.py  —  Matrix denoising via gap-shrinkage posterior
                       for λ₁‖θ‖_* + λ₂‖θ‖₁  (50×40)

Data-generating model
─────────────────────
    θ₀  : block-sparse rank-3 matrix (3 non-overlapping rank-1 blocks, each
           5×5, with amplitudes 10 / 7 / 4).  True signal: low-rank AND sparse.
    Y   = θ₀ + ε,   ε_{ij} ~ iid N(0, σ²)      (matrix denoising)

Gap-shrinkage posterior  (full Fenchel gap, β = Y)
──────────────────────────────────────────────────
    G̃(A,B,v₁,v₂) = ½‖Y − AB^T − v₁ − v₂‖_F²
                   + λ₁/2(‖A‖_F²+‖B‖_F²)
                   + λ₂‖AB^T‖₁
                   − ⟨v₁+v₂, AB^T⟩  ≥ 0,
    with  ‖v₁‖_op ≤ λ₁  and  |(v₂)_ij| ≤ λ₂.

    π(A,B,v₁,v₂,λ₁,λ₂ | Y) ∝ exp(−α G̃) × Exp(λ₁) × Exp(λ₂)

    G̃ = 0 exactly at the ADMM solution (θ̂, v₁*, v₂*), so the posterior
    concentrates near ADMM(Y; λ₁, λ₂) as α → ∞.

    Key advantage over separate-likelihood formulation: no σ² parameter
    → avoids narrow-posterior scalar bottleneck that kills BarkerMH mixing.

Reference estimator
───────────────────
    ADMM on Y:  θ̂ = argmin_θ ½‖Y−θ‖² + λ₁‖θ‖_* + λ₂‖θ‖₁

Run:  mamba run -n leo python sim_nuclear_l1.py
"""

import os
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.distributions import ImproperUniform, constraints as C
from numpyro.infer import MCMC, NUTS, BarkerMH, init_to_value
import arviz as az
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)

SIMS_DIR  = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(SIMS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# Hyperparameters
# ─────────────────────────────────────────────────────────────────────────────
p1, p2 = 50, 40
lam1   = 1.0    # nuclear-norm weight
lam2   = 0.5    # ℓ₁ weight
sigma  = 0.3    # observation noise std
S      = 100    # number of iid replicates
alpha  = 1000   # gap-shrinkage concentration
RANK   = 5      # variational rank (≥ rank of θ₀ = 3)

# ─────────────────────────────────────────────────────────────────────────────
# ADMM helpers
# ─────────────────────────────────────────────────────────────────────────────
def svd_soft(M, tau):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ np.diag(np.maximum(s - tau, 0.0)) @ Vt

def soft(M, tau):
    return np.sign(M) * np.maximum(np.abs(M) - tau, 0.0)

def admm_solve(beta, lam1, lam2, rho=1.0, max_iter=5000, tol=1e-8):
    """min_θ ½‖θ−β‖² + λ₁‖θ‖_* + λ₂‖θ‖₁  via ADMM (θ=x splitting)."""
    theta = beta.copy();  x = theta.copy();  u = np.zeros_like(beta)
    for _ in range(max_iter):
        theta  = svd_soft((beta + rho * (x - u)) / (1 + rho), lam1 / (1 + rho))
        x      = soft(theta + u, lam2 / rho)
        u     += theta - x
        if np.linalg.norm(theta - x, 'fro') < tol:
            break
    return theta

# ─────────────────────────────────────────────────────────────────────────────
# True θ₀: block-sparse, rank 3
# Three non-overlapping 5×5 rank-1 blocks with amplitudes 10, 7, 4.
# Each block contributes one singular value; entries are ~amplitude/5,
# well above the ℓ₁ threshold lam2 = 0.5.
# ─────────────────────────────────────────────────────────────────────────────
rng    = np.random.default_rng(42)
theta0 = np.zeros((p1, p2))

blocks = [
    (slice(0,  5),  slice(0,  5),  10.0),
    (slice(15, 20), slice(13, 18),  7.0),
    (slice(30, 35), slice(26, 31),  4.0),
]
for rs, cs, amp in blocks:
    u = rng.standard_normal(5);  u /= np.linalg.norm(u)
    v = rng.standard_normal(5);  v /= np.linalg.norm(v)
    theta0[rs, cs] = amp * np.outer(u, v)

sv0       = np.linalg.svd(theta0, compute_uv=False)
eff_rank0 = int((sv0 > 1e-3).sum())
sparsity0 = float((np.abs(theta0) < 1e-4).mean())
print(f"True θ₀:  eff. rank={eff_rank0},  sparsity={sparsity0:.1%},  "
      f"‖θ₀‖_F={np.linalg.norm(theta0,'fro'):.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# S iid replicates; sufficient statistic is sample mean Ȳ ~ N(θ₀, σ²/S)
# ─────────────────────────────────────────────────────────────────────────────
Y_all  = theta0[None] + sigma * rng.standard_normal((S, p1, p2))
Y_np   = Y_all.mean(axis=0)                         # sample mean Ȳ
Y      = jnp.array(Y_np)
sigma_eff = sigma / np.sqrt(S)
print(f"Replicates: S={S},  σ={sigma},  σ_eff={sigma_eff:.4f},  "
      f"‖Ȳ−θ₀‖_F={np.linalg.norm(Y_np-theta0,'fro'):.3f},  "
      f"SNR_eff={np.linalg.norm(theta0,'fro')/sigma_eff:.1f}")

# ─────────────────────────────────────────────────────────────────────────────
# Reference: ADMM applied to sample mean Ȳ
# ─────────────────────────────────────────────────────────────────────────────
theta_admm = admm_solve(Y_np, lam1, lam2)
sv_admm    = np.linalg.svd(theta_admm, compute_uv=False)
print(f"ADMM(Ȳ):  eff. rank={int((sv_admm>1e-3).sum())},  "
      f"sparsity={float((np.abs(theta_admm)<1e-3).mean()):.1%},  "
      f"‖ADMM(Ȳ)−θ₀‖_F={np.linalg.norm(theta_admm-theta0,'fro'):.4f}")
print()

# ─────────────────────────────────────────────────────────────────────────────
# NumPyro model: gap-shrinkage prior (β diffuse) + Gaussian likelihood
# ─────────────────────────────────────────────────────────────────────────────
def op_norm_lowrank(P, Q, jitter=1e-10):
    """‖P Q^T‖_op via r×r eigendecomposition — O(r³) instead of O(p₁p₂r) SVD.
    Uses: ‖P Q^T‖_op² = λ_max((P^T P)(Q^T Q)) = λ_max(L^T (Q^T Q) L)
    where L is the Cholesky factor of P^T P.  All operations are r×r."""
    r = P.shape[1]
    C = P.T @ P + jitter * jnp.eye(r)   # (r, r) PSD
    D = Q.T @ Q                          # (r, r) PSD
    L = jnp.linalg.cholesky(C)          # (r, r), differentiable
    sym = L.T @ D @ L                    # (r, r) symmetric PSD
    max_ev = jnp.linalg.eigvalsh(sym).max()
    return jnp.sqrt(jnp.maximum(max_ev, 0.))

def model(Y, alpha, rank, S=1):
    p1, p2 = Y.shape

    # Inverse-Gaussian-type priors on λ: π(λ) ∝ exp(-10λ - 10/λ), mode at λ=1
    lam1 = numpyro.sample("lam1", ImproperUniform(C.positive, (), ()))
    lam2 = numpyro.sample("lam2", ImproperUniform(C.positive, (), ()))
    numpyro.factor("lam1_prior", -10. * lam1 - 10. / lam1)
    numpyro.factor("lam2_prior", -10. * lam2 - 10. / lam2)

    # Noise variance prior
    sigma2 = numpyro.sample("sigma2", dist.InverseGamma(5., 0.5))  # mean=0.125, mode≈0.083, stronger shrinkage

    # θ = AB^T  (variational nuclear norm) — flat prior on A, B
    A = numpyro.sample("A", ImproperUniform(C.real, (), (p1, rank)))
    B = numpyro.sample("B", ImproperUniform(C.real, (), (p2, rank)))
    theta = A @ B.T
    numpyro.deterministic("theta", theta)

    # v₁ ∈ op-norm ball — low-rank reparameterization: v1 = (P Q^T)/‖P Q^T‖_op * λ₁ sigmoid(r1)
    # Optimal dual has rank ≤ rank(θ); Normal(0,1) prior adds curvature (only direction matters).
    P  = numpyro.sample("P",  dist.Normal(0., 1.).expand([p1, rank]).to_event(2))
    Q  = numpyro.sample("Q",  dist.Normal(0., 1.).expand([p2, rank]).to_event(2))
    r1 = numpyro.sample("r1", ImproperUniform(C.real, (), ()))
    PQ = P @ Q.T
    v1 = PQ / jnp.maximum(op_norm_lowrank(P, Q), 1e-10) * (lam1 * jax.nn.sigmoid(r1))

    # v₂ ∈ ℓ∞ ball  |(v₂)_ij| ≤ λ₂
    # Normal(0,5) prior on V2: proper, diffuse over (-lam2, lam2) after tanh.
    V2 = numpyro.sample("V2", dist.Normal(0., 5.).expand([p1, p2]).to_event(2))
    v2 = lam2 * jnp.tanh(V2)

    # N(0, 10²) prior on β = θ + v₁ + v₂  (diffuse prior on input to proximal)
    beta = theta + v1 + v2
    numpyro.factor("beta_prior", -0.5 / 100. * jnp.sum(beta ** 2))   # log N(β; 0, 10²I)

    # Gap prior G̃₀ (pure structure prior; data fidelity handled by likelihood below)
    #   G̃₀ = λ₁/2(‖A‖²+‖B‖²) + λ₂‖θ‖₁ − ⟨v₁+v₂, θ⟩  ≥ 0
    gap0 = (0.5 * lam1 * (jnp.sum(A ** 2) + jnp.sum(B ** 2))
            + lam2 * jnp.sum(jnp.abs(theta))
            - jnp.sum((v1 + v2) * theta))
    numpyro.factor("gap_prior", -alpha * gap0)

    # Likelihood: Ȳ | θ, σ² ~ N(θ, σ²/S)  (sufficient statistic for S iid obs)
    numpyro.sample("Y_obs",
                   dist.Normal(theta, jnp.sqrt(sigma2 / S)).to_event(2), obs=Y)

# ─────────────────────────────────────────────────────────────────────────────
# MCMC
# ─────────────────────────────────────────────────────────────────────────────
N_WARMUP, N_SAMP = 5000, 3000

# Initialize at Ȳ (sample mean)
theta_init = Y_np
U_a, s_a, Vt_a = np.linalg.svd(theta_init, full_matrices=False)
r_init = min(RANK, int((s_a > 1e-6).sum()))

# A, B: balanced factorization of Ȳ (truncated to RANK)
A_init = np.zeros((p1, RANK))
B_init = np.zeros((p2, RANK))
A_init[:, :r_init] = U_a[:, :r_init] * np.sqrt(s_a[:r_init])
B_init[:, :r_init] = Vt_a[:r_init, :].T * np.sqrt(s_a[:r_init])

# P, Q: low-rank factors for v1 direction; P@Q^T = U_r Vt_r  (op-norm = 1)
P_init = np.zeros((p1, RANK))
Q_init = np.zeros((p2, RANK))
P_init[:, :r_init] = U_a[:, :r_init]
Q_init[:, :r_init] = Vt_a[:r_init, :].T
r1_init = 10.0   # sigmoid(10) ≈ 1  ⟹  ‖v1‖_op ≈ lam1

# V2: ℓ₁ subgradient at Ȳ
V2_init = np.arctanh(np.sign(theta_init) * 0.999)

init_vals = {
    "lam1":   jnp.array(lam1),
    "lam2":   jnp.array(lam2),
    "sigma2": jnp.array(sigma ** 2),
    "A":    jnp.array(A_init),
    "B":    jnp.array(B_init),
    "P":    jnp.array(P_init),
    "Q":    jnp.array(Q_init),
    "r1":   jnp.array(r1_init),
    "V2":   jnp.array(V2_init),
}

print(f"NUTS  (α={alpha}, σ_data={sigma}, rank={RANK}, λ~InvGaussian, "
      f"v1 op_norm via {RANK}×{RANK} eigen, init=Ȳ) …")
kernel = NUTS(model, init_strategy=init_to_value(values=init_vals))
mcmc = MCMC(kernel, num_warmup=N_WARMUP, num_samples=N_SAMP, progress_bar=True)
mcmc.run(jax.random.PRNGKey(0), Y, alpha, RANK, S)

samps        = mcmc.get_samples(group_by_chain=False)
theta_samps  = np.array(samps["theta"])      # (N_SAMP, p1, p2)
lam1_samps   = np.array(samps["lam1"])       # (N_SAMP,)
lam2_samps   = np.array(samps["lam2"])       # (N_SAMP,)
sigma2_samps = np.array(samps["sigma2"])     # (N_SAMP,)
theta_mean   = theta_samps.mean(axis=0)

sv_mean  = np.linalg.svd(theta_mean, compute_uv=False)
err_gs   = np.linalg.norm(theta_mean  - theta0, 'fro')
err_admm = np.linalg.norm(theta_admm  - theta0, 'fro')
err_Y    = np.linalg.norm(Y_np        - theta0, 'fro')
print(f"\n  ‖Y − θ₀‖_F          = {err_Y:.4f}")
print(f"  ‖ADMM(Y) − θ₀‖_F    = {err_admm:.4f}")
print(f"  ‖E[θ|Y] − θ₀‖_F     = {err_gs:.4f}")
print(f"  E[θ|Y]: eff. rank={int((sv_mean>1e-3).sum())},  "
      f"sparsity={float((np.abs(theta_mean)<1e-3).mean()):.1%}")
print(f"  λ₁:  mean={lam1_samps.mean():.3f}, std={lam1_samps.std():.3f}  (ADMM ref={lam1})")
print(f"  λ₂:  mean={lam2_samps.mean():.3f}, std={lam2_samps.std():.3f}  (ADMM ref={lam2})")
print(f"  σ²:  mean={sigma2_samps.mean():.4f}, std={sigma2_samps.std():.4f}  "
      f"(true={sigma**2:.4f})")

# ─────────────────────────────────────────────────────────────────────────────
# Diagnostics: ESS, trace plots, ACF
# ─────────────────────────────────────────────────────────────────────────────
idata = az.from_numpyro(mcmc)
ess   = az.ess(idata)

print(f"\n--- ESS ({N_SAMP} samples) ---")
print(f"  lam1:   {float(ess['lam1'].values):.1f}")
print(f"  lam2:   {float(ess['lam2'].values):.1f}")
print(f"  sigma2: {float(ess['sigma2'].values):.1f}")
theta_ess = np.array(ess['theta'].values)
print(f"  theta:  min={theta_ess.min():.1f},  median={np.median(theta_ess):.1f},  max={theta_ess.max():.1f}")

# Pick representative scalar chains: lam1, lam2, sigma2, one active theta entry
ri, ci = 2, 2   # inside the first block
scalar_chains = {
    r"$\lambda_1$":   lam1_samps,
    r"$\lambda_2$":   lam2_samps,
    r"$\sigma^2$":    sigma2_samps,
    r"$\theta_{2,2}$": theta_samps[:, ri, ci],
}

nlags = min(100, N_SAMP // 2)
fig_diag, axes = plt.subplots(len(scalar_chains), 3,
                               figsize=(14, 3 * len(scalar_chains)))
for row, (name, chain) in enumerate(scalar_chains.items()):
    # trace
    ax_tr = axes[row, 0]
    ax_tr.plot(chain, lw=0.4, color="#2196F3", alpha=0.8)
    ax_tr.set_ylabel(name, fontsize=10)
    ax_tr.set_xlabel("iteration" if row == len(scalar_chains)-1 else "")
    ax_tr.spines[["top","right"]].set_visible(False)
    if row == 0: ax_tr.set_title("Trace", fontsize=11)

    # running mean
    ax_rm = axes[row, 1]
    ax_rm.plot(np.cumsum(chain) / np.arange(1, len(chain)+1),
               lw=0.8, color="#E91E63")
    ax_rm.axhline(chain.mean(), color="black", lw=0.8, ls="--")
    ax_rm.set_xlabel("iteration" if row == len(scalar_chains)-1 else "")
    ax_rm.spines[["top","right"]].set_visible(False)
    if row == 0: ax_rm.set_title("Running mean", fontsize=11)

    # ACF
    ax_ac = axes[row, 2]
    acf_vals = np.array([1.0] + [np.corrcoef(chain[:-k], chain[k:])[0,1]
                                  for k in range(1, nlags+1)])
    ax_ac.bar(range(nlags+1), acf_vals, width=1.0, color="#4CAF50", alpha=0.7)
    ax_ac.axhline(0, color="black", lw=0.6)
    ax_ac.axhline(1.96/np.sqrt(N_SAMP), color="red", lw=0.8, ls="--")
    ax_ac.axhline(-1.96/np.sqrt(N_SAMP), color="red", lw=0.8, ls="--")
    ax_ac.set_xlabel("lag" if row == len(scalar_chains)-1 else "")
    ax_ac.set_ylim(-0.2, 1.05)
    ax_ac.spines[["top","right"]].set_visible(False)
    if row == 0: ax_ac.set_title("ACF", fontsize=11)

fig_diag.suptitle(
    rf"Diagnostics — BarkerMH  ($\alpha={alpha},\;\sigma={sigma}$, init=$\theta_0$)",
    fontsize=12)
fig_diag.tight_layout()
out_diag = os.path.join(PLOTS_DIR, "sim_nuclear_l1_diagnostics.pdf")
fig_diag.savefig(out_diag, bbox_inches="tight")
fig_diag.savefig(out_diag.replace(".pdf",".png"), dpi=150, bbox_inches="tight")
print(f"\nSaved {out_diag}")
plt.close(fig_diag)

# ─────────────────────────────────────────────────────────────────────────────
# Plot 1 — heatmap grid
# ─────────────────────────────────────────────────────────────────────────────
vmax   = max(np.abs(theta0).max(), np.abs(Y_np).max())
labels = [r"True $\theta_0$ (rank-3, sparse)",
          r"Noisy obs. $Y$",
          r"ADMM$(\,Y\,)$",
          r"Gap-shrink $\mathrm{E}[\theta\mid Y]$"]
mats   = [theta0, Y_np, theta_admm, theta_mean]

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
for ax, mat, title in zip(axes, mats, labels):
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("column", fontsize=10)
    ax.set_ylabel("row", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle(
    rf"$50\times40$ matrix denoising: gap-shrinkage prior for "
    rf"$\lambda_1\|\cdot\|_*+\lambda_2\|\cdot\|_1$"
    rf"  ($\hat\lambda_1={lam1_samps.mean():.2f},\;"
    rf"\hat\lambda_2={lam2_samps.mean():.2f},\;\sigma={sigma},\;\alpha={alpha}$)",
    fontsize=12)
fig.tight_layout()
out1 = os.path.join(PLOTS_DIR, "sim_nuclear_l1_heatmap.pdf")
fig.savefig(out1, bbox_inches="tight")
fig.savefig(out1.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"\nSaved {out1}")
plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
# Plot 2 — singular value spectrum
# ─────────────────────────────────────────────────────────────────────────────
sv_Y = np.linalg.svd(Y_np, compute_uv=False)
k    = 10

fig2, ax2 = plt.subplots(figsize=(7, 4))
ax2.plot(range(1, k+1), sv0[:k],       "k*-",  lw=1.5, ms=8,  label=r"True $\theta_0$")
ax2.plot(range(1, k+1), sv_Y[:k],      "o-",   lw=1,   color="#9E9E9E", label=r"Noisy $Y$")
ax2.plot(range(1, k+1), sv_admm[:k],   "s--",  lw=1.5, color="#2196F3", label=r"ADMM$(Y)$")
ax2.plot(range(1, k+1), sv_mean[:k],   "^-",   lw=1.5, color="#E91E63",
         label=r"Gap-shrink $\mathrm{E}[\theta\mid Y]$")
ax2.set_xlabel("singular value index", fontsize=12)
ax2.set_ylabel("singular value", fontsize=12)
ax2.set_title(rf"Singular values  ($\hat\lambda_1={lam1_samps.mean():.2f},\;"
              rf"\hat\lambda_2={lam2_samps.mean():.2f},\;\sigma={sigma}$)",
              fontsize=12)
ax2.legend(fontsize=10)
ax2.spines[["top", "right"]].set_visible(False)
fig2.tight_layout()
out2 = os.path.join(PLOTS_DIR, "sim_nuclear_l1_sv.pdf")
fig2.savefig(out2, bbox_inches="tight")
fig2.savefig(out2.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"Saved {out2}")
plt.close(fig2)

# ─────────────────────────────────────────────────────────────────────────────
# Plot 3 — posterior of λ₁ and λ₂
# ─────────────────────────────────────────────────────────────────────────────
fig3, (ax3a, ax3b, ax3c) = plt.subplots(1, 3, figsize=(13, 4))
for ax, s, name, ref_val, ref_label, color in [
        (ax3a, lam1_samps,   r"$\lambda_1$  (nuclear norm)",
         lam1,      f"ADMM ref {lam1}",    "#2196F3"),
        (ax3b, lam2_samps,   r"$\lambda_2$  ($\ell_1$)",
         lam2,      f"ADMM ref {lam2}",    "#E91E63"),
        (ax3c, sigma2_samps, r"$\sigma^2$  (noise variance)",
         sigma**2,  f"true {sigma**2:.2f}", "#4CAF50")]:
    ax.hist(s, bins=40, color=color, alpha=0.7, density=True)
    ax.axvline(ref_val,   color="black",   lw=1.5, ls="--", label=ref_label)
    ax.axvline(s.mean(),  color="crimson", lw=1.5, ls="-",
               label=f"post. mean {s.mean():.3f}")
    ax.set_xlabel(name, fontsize=12)
    ax.set_ylabel("density", fontsize=11)
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
fig3.suptitle(rf"Posterior of hyperparameters  ($\alpha={alpha}$)", fontsize=12)
fig3.tight_layout()
out3 = os.path.join(PLOTS_DIR, "sim_nuclear_l1_lam.pdf")
fig3.savefig(out3, bbox_inches="tight")
fig3.savefig(out3.replace(".pdf", ".png"), dpi=150, bbox_inches="tight")
print(f"Saved {out3}")
plt.close(fig3)
