"""
sim_nuclear_l1_exact.py — MCMC with the exact projected prior for nuclear+ℓ₁.

Model
─────
  β          ~ N(0, 100·I)   elementwise
  θ          = prox_{λ₁‖·‖_* + λ₂‖·‖₁}(β)   [cold-start ADMM]
  ‖θ‖_*     ~ Exp(c_nuc)   prior on nuclear norm of θ
  ‖θ‖₁      ~ Exp(c_l1)    prior on ℓ₁ norm of θ
  Ȳ | θ, σ² ~ N(θ, (σ²/S)·I)
  σ²         ~ InvGamma(5, 0.5)

No direct prior on λ₁, λ₂; their effect enters only through θ's norms.

MCMC steps per iteration
─────────────────────────
  1. β     — full-matrix RW-MH  (one cold-start ADMM per proposal)
  2. λ₁    — log-scale RW-MH   (one cold-start ADMM per proposal)
  3. λ₂    — log-scale RW-MH   (one cold-start ADMM per proposal)
  4. σ²    — exact InvGamma conjugate update

Same data seed as sim_nuclear_l1_gibbs.py for direct comparison.
Run:  mamba run -n leo python sim_nuclear_l1_exact.py
"""

import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────────────────────
# Hyperparameters  (match sim_nuclear_l1_gibbs.py)
# ─────────────────────────────────────────────────────────────────────────────
p1, p2       = 50, 40
lam1_ref     = 1.0
lam2_ref     = 0.5
sigma        = 0.3
S            = 100
N_WARMUP     = 3000
N_SAMP       = 3000

# Exponential prior rates on θ norms.
# Effective regularization ≈ C_NUC / (S/σ²) = C_NUC/1111; set C_NUC≈1111 to
# match λ₁=1 in ADMM, C_L1≈556 to match λ₂=0.5.
C_NUC = 1111.   # rate for Exp prior on ‖θ‖_*
C_L1  = 556.    # rate for Exp prior on ‖θ‖₁

SIMS_DIR  = os.path.dirname(os.path.abspath(__file__))
PLOTS_DIR = os.path.join(SIMS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# ADMM helpers
# ─────────────────────────────────────────────────────────────────────────────
def svd_soft(M, tau):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ np.diag(np.maximum(s - tau, 0.)) @ Vt

def soft(M, tau):
    return np.sign(M) * np.maximum(np.abs(M) - tau, 0.)

def admm_proj(beta, l1, l2, rho=1.0, max_iter=2000, tol=1e-6):
    """Cold-start ADMM for prox_{l1‖·‖_* + l2‖·‖₁}(beta).
    Always starts from (0,0,0) for guaranteed convergence."""
    theta = np.zeros_like(beta)
    x     = np.zeros_like(beta)
    u     = np.zeros_like(beta)
    for k in range(max_iter):
        theta = svd_soft((beta + rho * (x - u)) / (1. + rho), l1 / (1. + rho))
        x_new = soft(theta + u, l2 / rho)
        u    += theta - x_new
        if np.linalg.norm(theta - x_new, 'fro') < tol:
            return theta, k + 1
        x = x_new
    return theta, max_iter

# ─────────────────────────────────────────────────────────────────────────────
# True θ₀  (same seed as sim_nuclear_l1_gibbs.py)
# ─────────────────────────────────────────────────────────────────────────────
rng    = np.random.default_rng(42)
theta0 = np.zeros((p1, p2))
for rs, cs, amp in [(slice(0,5),   slice(0,5),   10.),
                    (slice(15,20), slice(13,18),   7.),
                    (slice(30,35), slice(26,31),   4.)]:
    u = rng.standard_normal(5); u /= np.linalg.norm(u)
    v = rng.standard_normal(5); v /= np.linalg.norm(v)
    theta0[rs, cs] = amp * np.outer(u, v)

sv0       = np.linalg.svd(theta0, compute_uv=False)
eff_rank0 = int((sv0 > 1e-3).sum())
sparsity0 = float((np.abs(theta0) < 1e-4).mean())
print(f"True θ₀:  eff. rank={eff_rank0},  sparsity={sparsity0:.1%},  "
      f"‖θ₀‖_F={np.linalg.norm(theta0,'fro'):.3f}", flush=True)

# ─────────────────────────────────────────────────────────────────────────────
# Data: S replicates, sufficient statistic Ȳ
# ─────────────────────────────────────────────────────────────────────────────
Y_all = theta0[None] + sigma * rng.standard_normal((S, p1, p2))
Y     = Y_all.mean(axis=0)
sigma_eff = sigma / np.sqrt(S)
print(f"Replicates: S={S},  σ={sigma},  σ_eff={sigma_eff:.4f},  "
      f"‖Ȳ−θ₀‖_F={np.linalg.norm(Y-theta0,'fro'):.3f}", flush=True)

# ADMM on Ȳ for reference (used in plots)
theta_admm, _ = admm_proj(Y, lam1_ref, lam2_ref, max_iter=5000, tol=1e-8)
print(f"ADMM(Ȳ):  ‖ADMM(Ȳ)−θ₀‖_F={np.linalg.norm(theta_admm-theta0,'fro'):.4f}\n",
      flush=True)

# Precompute within-replicate sum-of-squares (constant; identifies σ² even at θ=Ȳ)
ss_within = float(np.sum((Y_all - Y[None])**2))

# ─────────────────────────────────────────────────────────────────────────────
# Initialise β at the inverse-prox of Ȳ:
#   β₀ = U_Y · diag(s_Y + λ₁) · V_Y' + λ₂ · sign(Y)
# so that prox_{λ₁‖·‖_* + λ₂‖·‖₁}(β₀) ≈ Y
# ─────────────────────────────────────────────────────────────────────────────
def inv_prox_init(Z, l1, l2):
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    return U @ np.diag(s + l1) @ Vt + l2 * np.sign(Z)

# ─────────────────────────────────────────────────────────────────────────────
# Log-posterior components
# ─────────────────────────────────────────────────────────────────────────────
def log_lik(theta, sigma2):
    """Full-data log-likelihood (up to constants independent of theta, sigma2)."""
    return (-S * p1 * p2 / 2. * np.log(sigma2)
            - 0.5 / sigma2 * (ss_within + S * np.sum((Y - theta)**2)))

def log_prior_beta(beta):
    return -0.5 / 100. * np.sum(beta**2)

def log_norm_prior(theta):
    """Exp(C_NUC) prior on ‖θ‖_*  ×  Exp(C_L1) prior on ‖θ‖₁."""
    nuc = np.sum(np.linalg.svd(theta, compute_uv=False))
    l1  = np.sum(np.abs(theta))
    return -C_NUC * nuc - C_L1 * l1

def log_joint(theta, beta, sigma2):
    return log_lik(theta, sigma2) + log_prior_beta(beta) + log_norm_prior(theta)

def update_sigma2(theta, rng_):
    """Full-data conjugate update: uses within-replicate SS + between SS."""
    a = 5. + S * p1 * p2 / 2.
    b = 0.5 + 0.5 * (ss_within + S * np.sum((Y - theta)**2))
    return 1. / rng_.gamma(a, 1. / b)

# ─────────────────────────────────────────────────────────────────────────────
# Adaptive step helper
# ─────────────────────────────────────────────────────────────────────────────
def adapt_step(rate, step, target=0.234, factor=1.2):
    if   rate > target + 0.10: return step * factor
    elif rate < target - 0.10: return step / factor
    return step

# ─────────────────────────────────────────────────────────────────────────────
# Initialise chain
# ─────────────────────────────────────────────────────────────────────────────
lam1   = float(lam1_ref)
lam2   = float(lam2_ref)
sigma2 = float(sigma**2)

beta        = inv_prox_init(Y, lam1, lam2)
theta, k0   = admm_proj(beta, lam1, lam2)

print(f"Init: β₀=inv_prox(Ȳ),  ADMM iters={k0},  "
      f"‖prox(β₀)−Ȳ‖_F={np.linalg.norm(theta-Y,'fro'):.4f}", flush=True)

step_beta = 0.05
step_lam1 = 0.5
step_lam2 = 0.5

# ─────────────────────────────────────────────────────────────────────────────
# MCMC
# ─────────────────────────────────────────────────────────────────────────────
samples    = dict(lam1=[], lam2=[], sigma2=[], theta=[])
acc_hist   = dict(beta=[], lam1=[], lam2=[])
admm_iters = []

lp_cur = log_joint(theta, beta, sigma2)

print(f"\nMCMC  (exact projected prior, Exp norm priors, "
      f"c_nuc={C_NUC}, c_l1={C_L1}, warmup={N_WARMUP}, samples={N_SAMP}) …\n",
      flush=True)
t0 = time.time()

for it in range(N_WARMUP + N_SAMP):

    # ── 1. β — full-matrix RW-MH ─────────────────────────────────────────────
    beta_p     = beta + step_beta * rng.standard_normal((p1, p2))
    th_p, n_it = admm_proj(beta_p, lam1, lam2)
    admm_iters.append(n_it)
    lp_p = log_joint(th_p, beta_p, sigma2)
    if np.log(rng.uniform()) < lp_p - lp_cur:
        beta, theta, lp_cur = beta_p, th_p, lp_p
        acc_hist['beta'].append(1.)
    else:
        acc_hist['beta'].append(0.)

    # ── 2. λ₁ — log-scale RW-MH ─────────────────────────────────────────────
    ll1_p  = np.log(lam1) + step_lam1 * rng.standard_normal()
    lam1_p = np.exp(ll1_p)
    th_p, n_it = admm_proj(beta, lam1_p, lam2)
    admm_iters.append(n_it)
    lp_p = log_joint(th_p, beta, sigma2) + ll1_p
    lp_c = lp_cur + np.log(lam1)
    if np.log(rng.uniform()) < lp_p - lp_c:
        lam1, theta, lp_cur = lam1_p, th_p, log_joint(th_p, beta, sigma2)
        acc_hist['lam1'].append(1.)
    else:
        acc_hist['lam1'].append(0.)

    # ── 3. λ₂ — log-scale RW-MH ─────────────────────────────────────────────
    ll2_p  = np.log(lam2) + step_lam2 * rng.standard_normal()
    lam2_p = np.exp(ll2_p)
    th_p, n_it = admm_proj(beta, lam1, lam2_p)
    admm_iters.append(n_it)
    lp_p = log_joint(th_p, beta, sigma2) + ll2_p
    lp_c = lp_cur + np.log(lam2)
    if np.log(rng.uniform()) < lp_p - lp_c:
        lam2, theta, lp_cur = lam2_p, th_p, log_joint(th_p, beta, sigma2)
        acc_hist['lam2'].append(1.)
    else:
        acc_hist['lam2'].append(0.)

    # ── 4. σ² — exact InvGamma ───────────────────────────────────────────────
    sigma2 = update_sigma2(theta, rng)
    lp_cur = log_joint(theta, beta, sigma2)

    # ── Adapt step sizes (every 200 steps during warmup) ─────────────────────
    if it < N_WARMUP and it % 200 == 199:
        W = 200
        step_beta = adapt_step(np.mean(acc_hist['beta'][-W:]), step_beta)
        step_lam1 = adapt_step(np.mean(acc_hist['lam1'][-W:]), step_lam1, target=0.44)
        step_lam2 = adapt_step(np.mean(acc_hist['lam2'][-W:]), step_lam2, target=0.44)

    if it == N_WARMUP - 1:
        print(f"  [step_beta={step_beta:.2e}  step_lam1={step_lam1:.3f}"
              f"  step_lam2={step_lam2:.3f}]", flush=True)

    # ── Collect post-warmup samples ───────────────────────────────────────────
    if it >= N_WARMUP:
        samples['lam1'].append(float(lam1))
        samples['lam2'].append(float(lam2))
        samples['sigma2'].append(float(sigma2))
        samples['theta'].append(theta.copy())

    if it % 500 == 0:
        phase = "warmup" if it < N_WARMUP else "samp "
        W = min(500, max(1, len(acc_hist['beta'])))
        mean_admm = float(np.mean(admm_iters[-1500:])) if admm_iters else 0.
        print(f"  it={it:5d} [{phase}]  λ₁={lam1:.3f}  λ₂={lam2:.3f}  "
              f"σ²={sigma2:.4f}  ADMM_iters={mean_admm:.1f}  t={time.time()-t0:.1f}s",
              flush=True)

elapsed = time.time() - t0
print(f"\nTotal time: {elapsed:.1f}s  ({elapsed/(N_WARMUP+N_SAMP)*1000:.1f} ms/iter)",
      flush=True)

# ─────────────────────────────────────────────────────────────────────────────
# Diagnostics
# ─────────────────────────────────────────────────────────────────────────────
lam1_s  = np.array(samples['lam1'])
lam2_s  = np.array(samples['lam2'])
sig2_s  = np.array(samples['sigma2'])
theta_s = np.array(samples['theta'])
theta_m = theta_s.mean(axis=0)

err_Y    = np.linalg.norm(Y        - theta0, 'fro')
err_admm = np.linalg.norm(theta_admm - theta0, 'fro')
err_gs   = np.linalg.norm(theta_m  - theta0, 'fro')
sv_m     = np.linalg.svd(theta_m, compute_uv=False)

print(f"\n  ‖Y − θ₀‖_F          = {err_Y:.4f}")
print(f"  ‖ADMM(Y) − θ₀‖_F    = {err_admm:.4f}")
print(f"  ‖E[θ|Y] − θ₀‖_F     = {err_gs:.4f}")
print(f"  E[θ|Y]: eff. rank={int((sv_m>1e-3).sum())},  "
      f"sparsity={float((np.abs(theta_m)<1e-3).mean()):.1%}")
print(f"  λ₁:  mean={lam1_s.mean():.3f}, std={lam1_s.std():.3f}  (ref={lam1_ref})")
print(f"  λ₂:  mean={lam2_s.mean():.3f}, std={lam2_s.std():.3f}  (ref={lam2_ref})")
print(f"  σ²:  mean={sig2_s.mean():.4f}, std={sig2_s.std():.4f}  (true={sigma**2:.4f})")
print(f"\n  ADMM iters (post-warmup):  mean={np.mean(admm_iters[3*N_WARMUP:]):.1f}"
      f"  max={max(admm_iters[3*N_WARMUP:])}")

def ess_iat(x):
    n = len(x); x = x - x.mean()
    ac = np.correlate(x, x, 'full')[n-1:]; ac /= max(ac[0], 1e-30)
    denom = 1.
    for k in range(1, n//2):
        pair = ac[2*k-1] + ac[2*k]
        if pair < 0.: break
        denom += 2. * pair
    return n / max(denom, 1.)

theta_ess = np.array([ess_iat(theta_s[:, i, j])
                      for i in range(p1) for j in range(p2)])
print(f"\n--- ESS ({N_SAMP} samples) ---")
print(f"  lam1:   {ess_iat(lam1_s):.1f}")
print(f"  lam2:   {ess_iat(lam2_s):.1f}")
print(f"  sigma2: {ess_iat(sig2_s):.1f}")
print(f"  theta:  min={theta_ess.min():.1f},  "
      f"median={np.median(theta_ess):.1f},  max={theta_ess.max():.1f}")

print(f"\nAcceptance rates (post-warmup):")
for k in ('beta', 'lam1', 'lam2'):
    print(f"  {k:5s}: {np.mean(acc_hist[k][-N_SAMP:]):.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

# ── Heatmaps ──────────────────────────────────────────────────────────────────
vmax  = max(np.abs(theta0).max(), np.abs(theta_admm).max(), np.abs(theta_m).max())
mats  = [theta0, theta_admm, theta_m]
titles= [r'True $\theta_0$', r'ADMM$(\bar Y)$', r'$E[\theta|\bar Y]$ exact']
fig2, axes2 = plt.subplots(1, 3, figsize=(13, 5))
for ax, mat, ttl in zip(axes2, mats, titles):
    im = ax.imshow(mat, aspect='auto', vmin=-vmax, vmax=vmax, cmap='RdBu_r')
    ax.set_title(ttl, fontsize=12)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig2.suptitle(
    rf'Exact projected prior  '
    rf'($\hat\lambda_1={lam1_s.mean():.2f},\;\hat\lambda_2={lam2_s.mean():.2f}$)',
    fontsize=12)
fig2.tight_layout()
p_hm = os.path.join(PLOTS_DIR, 'sim_nuclear_l1_exact_heatmap.pdf')
fig2.savefig(p_hm, bbox_inches='tight')
fig2.savefig(p_hm.replace('.pdf','.png'), dpi=150, bbox_inches='tight')
print(f'\nSaved {p_hm}')
plt.close(fig2)

# ── Posterior of λ₁, λ₂, σ² ──────────────────────────────────────────────────
fig3, (ax3a, ax3b, ax3c) = plt.subplots(1, 3, figsize=(13, 4))
for ax, s, name, ref, color in [
        (ax3a, lam1_s, r'$\lambda_1$', lam1_ref, 'steelblue'),
        (ax3b, lam2_s, r'$\lambda_2$', lam2_ref, '#E91E63'),
        (ax3c, sig2_s, r'$\sigma^2$',  sigma**2, '#4CAF50')]:
    ax.hist(s, bins=40, color=color, alpha=0.7, density=True)
    ax.axvline(ref,      color='k',       lw=1.5, ls='--', label=f'ref {ref:.2f}')
    ax.axvline(s.mean(), color='crimson', lw=1.5, ls='-',
               label=f'mean {s.mean():.3f}')
    ax.set_xlabel(name, fontsize=12); ax.legend(fontsize=9)
    ax.spines[['top','right']].set_visible(False)
fig3.suptitle(r'Posterior hyperparameters — exact projected prior', fontsize=12)
fig3.tight_layout()
p3 = os.path.join(PLOTS_DIR, 'sim_nuclear_l1_exact_lam.pdf')
fig3.savefig(p3, bbox_inches='tight')
fig3.savefig(p3.replace('.pdf','.png'), dpi=150, bbox_inches='tight')
print(f'Saved {p3}')
plt.close(fig3)

# ── Posterior singular values (violin) ────────────────────────────────────────
sv_s   = np.linalg.svd(theta_s, compute_uv=False)
n_show = int((sv0 > 1e-3).sum()) + 3
n_show = min(n_show, sv_s.shape[1])

fig4, ax4 = plt.subplots(figsize=(8, 4))
parts = ax4.violinplot([sv_s[:, k] for k in range(n_show)],
                       positions=range(1, n_show + 1),
                       showmedians=True, showextrema=False)
for pc in parts['bodies']:
    pc.set_facecolor('steelblue'); pc.set_alpha(0.6)
parts['cmedians'].set_color('steelblue'); parts['cmedians'].set_linewidth(1.5)
ax4.scatter(range(1, n_show + 1), sv0[:n_show],
            color='red', zorder=5, s=50, marker='D', label=r'$\rho_k(\theta_0)$')
ax4.scatter(range(1, n_show + 1), sv_m[:n_show],
            color='black', zorder=5, s=50, marker='o', label=r'$\rho_k(\bar\theta)$')
ax4.set_xticks(range(1, n_show + 1))
ax4.set_xticklabels([rf'$\rho_{k+1}$' for k in range(n_show)], fontsize=11)
ax4.set_ylabel('singular value')
ax4.legend(fontsize=9)
ax4.spines[['top', 'right']].set_visible(False)
fig4.suptitle(rf'Posterior singular values — exact projected prior ({N_SAMP} samples)',
              fontsize=12)
fig4.tight_layout()
p_sv = os.path.join(PLOTS_DIR, 'sim_nuclear_l1_exact_sv.pdf')
fig4.savefig(p_sv, bbox_inches='tight')
fig4.savefig(p_sv.replace('.pdf','.png'), dpi=150, bbox_inches='tight')
print(f'Saved {p_sv}')
plt.close(fig4)
