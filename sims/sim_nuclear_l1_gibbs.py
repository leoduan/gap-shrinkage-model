"""
sim_nuclear_l1_gibbs.py  —  Gibbs sampler for the nuclear-norm + ℓ₁
                             gap-shrinkage prior (50×40 matrix denoising).

Same model as sim_nuclear_l1.py; sampled via Gibbs instead of NUTS.

Parameterisation
────────────────
    θ = A B^T,   A ∈ R^{p₁×r},  B ∈ R^{p₂×r}
    λ₁ = ‖V₁‖_op (power-iter approx);  V₁∈R^{p₁×p₂}  (unconstrained);  v₁ = V₁
    v₂ = λ₂ · tanh(V₂),       V₂∈R^{p₁×p₂}
    β  = θ + v₁ + v₂

    log π ∝  −(S/2σ²)‖Ȳ−θ‖²  −  α·gap₀  −  ‖β‖²/200
             + log π(λ₁) + log π(λ₂) + log π(σ²)

    gap₀ = λ₁/2·(‖A‖²+‖B‖²) + λ₂‖θ‖₁ − ⟨v₁+v₂, θ⟩

Gibbs steps
───────────
    Exact (conjugate):
      A rows   — batch Gaussian via RANK×RANK Cholesky (data augmentation)
      B cols   — batch Gaussian via RANK×RANK Cholesky (data augmentation)
      τ        — InverseGaussian(|θ_ij|/(αλ₂), θ_ij²)  [ℓ₁ augmentation]
      σ²       — InverseGamma(5 + p₁p₂/2,  0.5 + S/2·‖Ȳ−θ‖²)

    MH within Gibbs (log-scale or element-wise RW):
      λ₂       — log-scale RW (marginal: τ integrated out)
      V₁       — row-wise RW (unconstrained);  λ₁ = ‖V₁‖_F derived
      V₂       — element-wise vectorised RW  (2000 accept/rejects in parallel)

Data augmentation for ℓ₁
──────────────────────────
    exp(−αλ₂|θ_ij|)  ↔  N(θ_ij; 0, τ_ij) · Exp(τ_ij; (αλ₂)²/2)

    After augmentation the terms involving A or B are all quadratic → conjugate.

Run:  mamba run -n leo python sim_nuclear_l1_gibbs.py
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────────────────────────
# Hyperparameters  (match sim_nuclear_l1.py)
# ─────────────────────────────────────────────────────────────────────────────
p1, p2       = 50, 40
lam1_ref     = 0.8   # match lam1_gen so sampler starts at the true ADMM parameters
lam2_ref     = 0.01  # used only for ADMM(Ȳ) reference estimate
LAM2_FIXED   = 1.0   # λ₂ fixed (not sampled); controls ℓ₁ ball radius
sigma        = 0.3
S            = 100
alpha        = 1000   # nuclear-norm coupling
alpha_l1     = 100    # ℓ₁-norm coupling  (weaker → less shrinkage toward sparsity)
RANK         = 5
N_WARMUP     = 3000
N_SAMP       = 3000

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

def admm_solve(beta, l1, l2, rho=1.0, max_iter=5000, tol=1e-8):
    theta = beta.copy(); x = theta.copy(); u = np.zeros_like(beta)
    for _ in range(max_iter):
        theta = svd_soft((beta + rho*(x-u))/(1+rho), l1/(1+rho))
        x     = soft(theta+u, l2/rho)
        u    += theta - x
        if np.linalg.norm(theta-x, 'fro') < tol:
            break
    return theta

# ─────────────────────────────────────────────────────────────────────────────
# True θ₀: ADMM applied to a low-rank-signal + dense-noise matrix.
#   M = rank-3 signal (large amplitudes) + N(0, noise_sd²) elementwise
#   ADMM(M, lam1_gen, lam2_gen) recovers a low-rank sparse θ₀.
#   lam1_gen above the noise bulk edge (≈ noise_sd·(√p₁+√p₂)) keeps rank ≤ 3;
#   lam2_gen controls sparsity.
# ─────────────────────────────────────────────────────────────────────────────
noise_sd = 0.1
# Noise bulk edge ≈ noise_sd*(√p₁+√p₂) ≈ 0.1*(√50+√40) ≈ 1.34.
# lam1_gen above bulk edge zeros noise; below signal SVs 15,10,7 keeps rank 3.
lam1_gen = 2.7
lam2_gen = 0.33

rng = np.random.default_rng(42)
# Rank-3 signal: three random outer products with amplitudes 15, 10, 7
_amps = [15., 10., 7.]
M_signal = np.zeros((p1, p2))
for amp in _amps:
    u = rng.standard_normal(p1); u /= np.linalg.norm(u)
    v = rng.standard_normal(p2); v /= np.linalg.norm(v)
    M_signal += amp * np.outer(u, v)
M      = M_signal + noise_sd * rng.standard_normal((p1, p2))
theta0 = admm_solve(M, lam1_gen, lam2_gen)

sv0       = np.linalg.svd(theta0, compute_uv=False)
eff_rank0 = int((sv0 > 1e-3).sum())
sparsity0 = float((np.abs(theta0) < 1e-4).mean())
print(f"True θ₀:  eff. rank={eff_rank0},  sparsity={sparsity0:.1%},  "
      f"‖θ₀‖_F={np.linalg.norm(theta0,'fro'):.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# Data: S replicates, sufficient statistic Ȳ
# ─────────────────────────────────────────────────────────────────────────────
Y_all = theta0[None] + sigma * rng.standard_normal((S, p1, p2))
Y     = Y_all.mean(axis=0)                      # Ȳ ∈ R^{p₁×p₂}
sigma_eff = sigma / np.sqrt(S)
print(f"Replicates: S={S},  σ={sigma},  σ_eff={sigma_eff:.4f},  "
      f"‖Ȳ−θ₀‖_F={np.linalg.norm(Y-theta0,'fro'):.3f}")

theta_admm = admm_solve(Y, lam1_ref, lam2_ref)
print(f"ADMM(Ȳ):  ‖ADMM(Ȳ)−θ₀‖_F={np.linalg.norm(theta_admm-theta0,'fro'):.4f}\n")

# Precompute within-replicate sum-of-squares (constant; needed for full-data σ² update)
ss_within = float(np.sum((Y_all - Y[None])**2))


# ─────────────────────────────────────────────────────────────────────────────
# ── Approximate operator norm via power iteration  ────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def approx_op_norm(M, n_iter=10):
    """Operator norm (largest singular value) via power iteration.
    For a 50×40 matrix, 10 iterations is typically enough, but the starting
    vector must be good — here we warm-start with M[:,0] to avoid the
    underestimation that causes the gap to go negative."""
    p2_ = M.shape[1]
    v = M[:, 0] if M.shape[0] >= 1 else np.ones(p2_)
    nv = float(np.linalg.norm(v))
    v = v / max(nv, 1e-30) if M.shape[0] == M.shape[1] else np.ones(p2_) / np.sqrt(p2_)
    # Use exact SVD for correctness (small matrix: ~10 µs for 50×40)
    return max(float(np.linalg.svd(M, compute_uv=False)[0]), 1e-30)

# ─────────────────────────────────────────────────────────────────────────────
# ── Exact Gibbs: InverseGaussian samples for τ  ──────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
def sample_invgauss(mu, lam, rng_):
    """
    Sample X ~ InverseGaussian(mu, lam) element-wise (Michael et al. 1976).
    p(x) ∝ x^{-3/2} exp(−lam(x−mu)²/(2mu²x))
    """
    nu  = rng_.standard_normal(mu.shape)
    y   = nu**2
    # roots of the quadratic — take the smaller root first
    x   = (mu + mu**2 * y / (2.*lam)
           - mu / (2.*lam) * np.sqrt(np.maximum(4.*mu*lam*y + mu**2*y**2, 0.)))
    x   = np.maximum(x, 1e-30)
    z   = rng_.uniform(size=mu.shape)
    return np.where(z <= mu / (mu + x), x, mu**2 / x)

def update_tau(theta, lam2, alpha_l1_, rng_):
    """
    τ_ij | θ_ij, λ₂  ~  InvGaussian(μ = |θ_ij|/(α_l1·λ₂),  λ = θ_ij²)

    Derived from augmentation:
        exp(−α_l1·λ₂|θ|) ↔  ∫ N(θ;0,τ) · Exp(τ; (α_l1·λ₂)²/2) dτ
    """
    c       = alpha_l1_ * lam2
    abs_th  = np.abs(theta)
    mu      = np.where(abs_th < 1e-10, 1./c, abs_th / c)
    lam_ig  = np.where(abs_th < 1e-10, 1.0,  theta**2)
    tau     = sample_invgauss(mu, lam_ig, rng_)
    # near-zero entries: draw from Exponential prior Exp((αλ₂)²/2)
    tau_pr  = rng_.exponential(2./c**2, size=theta.shape)
    return np.where(abs_th < 1e-10, tau_pr, np.maximum(tau, 1e-30))

# ─────────────────────────────────────────────────────────────────────────────
# ── Exact Gibbs: rows of A  ───────────────────────────────────────────────────
#
# For row i,  a_i = A[i,:] ∈ R^r:
#   −log p(a_i | ·) =  S/(2σ²)‖ȳ_i − Ba_i‖²  +  αλ₁/2‖a_i‖²
#                    +  ½ a_i^T (B^T diag(1/τ_i) B) a_i
#                    −  α c_i^T B a_i          [coupling, c_i=(v1+v2)[i,:]]
#                    +  (1/200)‖Ba_i + c_i‖²   [β prior]
#
#   Precision:  Ω_i = (S/σ²+1/100)B^TB  +  αλ₁I  +  B^T diag(1/τ_i) B
#   Mean rhs:   h_i = (S/σ²)B^Tȳ_i  +  (α−1/100) B^T c_i
#
# All p₁ rows are conditionally independent → batch solve.
# ─────────────────────────────────────────────────────────────────────────────
def update_A(Y_, A, B, tau, v1, v2, sigma2, lam1, alpha_nuc_, alpha_l1_, S_, rng_):
    p1_, r = A.shape
    BtB  = B.T @ B                                         # (r, r)
    itau = np.minimum(1. / np.maximum(tau, 1e-30), 1e6)   # (p1, p2)
    BtauB = np.einsum('ij,jk,jl->ikl', itau, B, B)        # (p1, r, r)  ℓ₁ term
    Omega = (S_/sigma2 + 1./100.) * BtB[None] + BtauB + alpha_nuc_*lam1 * np.eye(r)[None]
    # RHS: split nuclear and ℓ₁ coupling
    h     = ((S_/sigma2) * (Y_ @ B)
             + (alpha_nuc_ - 1./100.) * (v1 @ B)
             + (alpha_l1_  - 1./100.) * (v2 @ B))
    tr    = np.diagonal(Omega, axis1=1, axis2=2).max(axis=-1, keepdims=True)[..., None]
    Omega += (1e-6 * tr) * np.eye(r)[None]
    L     = np.linalg.cholesky(Omega)
    mu    = np.linalg.solve(Omega, h[..., None])[..., 0]
    z     = rng_.standard_normal((p1_, r, 1))
    noise = np.linalg.solve(np.transpose(L, (0,2,1)), z)[..., 0]
    return mu + noise

# ─────────────────────────────────────────────────────────────────────────────
# ── Exact Gibbs: cols of B  ───────────────────────────────────────────────────
#   Symmetric to A (swap roles of rows/cols, p1↔p2, A↔B, τ row↔col).
# ─────────────────────────────────────────────────────────────────────────────
def update_B(Y_, A, B, tau, v1, v2, sigma2, lam1, alpha_nuc_, alpha_l1_, S_, rng_):
    p2_, r = B.shape
    AtA  = A.T @ A                                         # (r, r)
    itau = np.minimum(1. / np.maximum(tau, 1e-30), 1e6)
    AtauA = np.einsum('ij,ik,il->jkl', itau, A, A)        # (p2, r, r)
    Omega = (S_/sigma2 + 1./100.) * AtA[None] + AtauA + alpha_nuc_*lam1 * np.eye(r)[None]
    h     = ((S_/sigma2) * (Y_.T @ A)
             + (alpha_nuc_ - 1./100.) * (v1.T @ A)
             + (alpha_l1_  - 1./100.) * (v2.T @ A))
    tr    = np.diagonal(Omega, axis1=1, axis2=2).max(axis=-1, keepdims=True)[..., None]
    Omega += (1e-6 * tr) * np.eye(r)[None]
    L     = np.linalg.cholesky(Omega)
    mu    = np.linalg.solve(Omega, h[..., None])[..., 0]
    z     = rng_.standard_normal((p2_, r, 1))
    noise = np.linalg.solve(np.transpose(L, (0,2,1)), z)[..., 0]
    return mu + noise

# ─────────────────────────────────────────────────────────────────────────────
# ── Exact Gibbs: σ²  ──────────────────────────────────────────────────────────
#   σ² ~ InvGamma(5 + p₁p₂/2,  0.5 + S/2·‖Ȳ−θ‖²)
# ─────────────────────────────────────────────────────────────────────────────
def update_sigma2(Y_, theta, S_, rng_):
    """Full-data conjugate update: uses within-replicate SS + between SS."""
    n      = Y_.size
    a_post = 1. + S_ * n / 2.
    b_post = 1. + 0.5 * (ss_within + S_ * np.sum((Y_ - theta)**2))
    return 1. / rng_.gamma(a_post, 1./b_post)

# ─────────────────────────────────────────────────────────────────────────────
# ── MH: λ₂  ──────────────────────────────────────────────────────────────────
#   Conditioning on τ (augmented model):
#     π(λ₂) ∝ exp(−10λ₂ − 10/λ₂)
#     τ prior: −(αλ₂)²/2 · Σ τ_ij
#     coupling: +α·λ₂·⟨tanh(V₂), θ⟩
#     β prior: −(1/200)‖θ + v₁ + λ₂·tanh(V₂)‖²
# ─────────────────────────────────────────────────────────────────────────────
def _lp_lam2(lam2, theta, v1, V2, alpha_l1_):
    """Marginal log-density for λ₂ (τ integrated out).
    ∫ exp(−(α_l1·λ₂)²τ/2)·[prior on τ] dτ = exp(−α_l1·λ₂·|θ|)  (Wald marginalisation).
    Sampling from this avoids the τ–λ₂ near-collinearity that causes slow mixing."""
    if lam2 <= 0.:
        return -np.inf
    v2   = lam2 * np.tanh(V2)
    beta = theta + v1 + v2
    lp   = -10.*lam2 - 10./lam2
    lp  += -alpha_l1_ * lam2 * np.sum(np.abs(theta))
    lp  += alpha_l1_ * np.sum(v2 * theta)
    lp  += -0.5 / 100. * np.sum(beta**2)
    return lp

def update_lam2(lam2, theta, v1, V2, alpha_l1_, step, rng_):
    ll   = np.log(lam2)
    ll_p = ll + step * rng_.standard_normal()
    lp1  = _lp_lam2(lam2,         theta, v1, V2, alpha_l1_) + ll
    lp2  = _lp_lam2(np.exp(ll_p), theta, v1, V2, alpha_l1_) + ll_p
    acc  = np.log(rng_.uniform()) < lp2 - lp1
    return (np.exp(ll_p) if acc else lam2), bool(acc)

# ─────────────────────────────────────────────────────────────────────────────
# ── MH: V₁ scale  (log-scale RW on ‖V₁‖_F, direction fixed)  ────────────────
#   Marginalises over direction; directly moves λ₁ = ‖V₁‖_F.
# ─────────────────────────────────────────────────────────────────────────────
def update_V1_scale(V1, A, B, theta, v2, alpha_, step, rng_):
    """Log-scale RW MH on ‖V₁‖_op (power-iter approx) with direction D = V₁/‖V₁‖_op held fixed."""
    r = approx_op_norm(V1)
    if r < 1e-30:
        return V1, r, False
    D            = V1 / r
    nuclear_term = 0.5 * (np.sum(A**2) + np.sum(B**2))
    Dth          = float(np.sum(D * theta))

    def _lp_s(s):
        beta = theta + s * D + v2
        return (- 10.*s - 10./s - alpha_*s*nuclear_term
                + alpha_*s*Dth
                - 0.5/100. * np.sum(beta**2))

    ll   = np.log(r)
    ll_p = ll + step * rng_.standard_normal()
    r_p  = np.exp(ll_p)
    if np.log(rng_.uniform()) < _lp_s(r_p) + ll_p - _lp_s(r) - ll:
        return V1 * (r_p / r), r_p, True
    return V1, r, False


# ─────────────────────────────────────────────────────────────────────────────
# ── MH: V₁ direction  (row-wise RW, unconstrained;  λ₁ = ‖V₁‖_F)  ──────────
#   log π(V₁ | ...) ∝ −10λ₁ − 10/λ₁ − α·λ₁·½(‖A‖²+‖B‖²)
#                     + α·⟨V₁, θ⟩ − (1/200)·‖θ+V₁+v₂‖²
#   where λ₁ = ‖V₁‖_F.
# ─────────────────────────────────────────────────────────────────────────────
def update_V1_rows_rw(V1, A, B, theta, v2, alpha_, step, rng_):
    """Row-wise RW MH for V₁ (unconstrained).  λ₁ = ‖V₁‖_op (power-iter approx)."""
    p1_, p2_     = V1.shape
    nuclear_term = 0.5 * (np.sum(A**2) + np.sum(B**2))

    def _lp(M):
        r = approx_op_norm(M)
        if r < 1e-30:
            return -np.inf
        beta = theta + M + v2
        lp_  = -10.*r - 10./r - alpha_*r*nuclear_term
        lp_ += alpha_ * np.sum(M * theta)
        lp_ += -0.5 / 100. * np.sum(beta**2)
        return lp_

    lp_cur = _lp(V1)
    n_acc  = 0

    for i in range(p1_):
        V1_p = V1.copy()
        V1_p[i, :] += step * rng_.standard_normal(p2_)
        lp_p = _lp(V1_p)
        if np.log(rng_.uniform()) < lp_p - lp_cur:
            V1     = V1_p
            lp_cur = lp_p
            n_acc += 1

    return V1, n_acc / p1_

# ─────────────────────────────────────────────────────────────────────────────
# ── MH: V₂  (vectorised element-wise)  ───────────────────────────────────────
#   V₂_ij | · ~ π(V₂_ij) ∝ exp(−V₂_ij²/50 + α·λ₂·tanh(V₂_ij)·θ_ij
#                                − (1/200)·(θ_ij + v₁_ij + λ₂·tanh(V₂_ij))²)
#   Proposal: V₂_ij' = V₂_ij + ε·z,  z~N(0,1).  Accept/reject per element.
# ─────────────────────────────────────────────────────────────────────────────
def _lp_V2_elem(V2, v1, lam2, theta, alpha_l1_):
    v2   = lam2 * np.tanh(V2)
    lp   = alpha_l1_ * v2 * theta
    lp  += -0.5 / 100. * (theta + v1 + v2)**2
    return lp

def update_V2(V2, v1, lam2, theta, alpha_l1_, step, rng_):
    V2_p = V2 + step * rng_.standard_normal(V2.shape)
    lp1  = _lp_V2_elem(V2,   v1, lam2, theta, alpha_l1_)
    lp2  = _lp_V2_elem(V2_p, v1, lam2, theta, alpha_l1_)
    acc  = np.log(rng_.uniform(size=V2.shape)) < (lp2 - lp1)
    return np.where(acc, V2_p, V2), float(acc.mean())

# ─────────────────────────────────────────────────────────────────────────────
# Adaptive step-size helper (target acceptance ≈ 0.44 for scalar MH)
# ─────────────────────────────────────────────────────────────────────────────
def adapt_step(rate, step, target=0.44, factor=1.2):  # MALA callers pass target=0.574
    if   rate > target + 0.10: return step * factor
    elif rate < target - 0.10: return step / factor
    return step

# ─────────────────────────────────────────────────────────────────────────────
# Initialise from Ȳ  (same as sim_nuclear_l1.py)
# ─────────────────────────────────────────────────────────────────────────────
theta_init      = Y.copy()
U_a, s_a, Vt_a = np.linalg.svd(theta_init, full_matrices=False)
r_init          = min(RANK, int((s_a > 1e-6).sum()))

A  = np.zeros((p1, RANK)); A[:, :r_init] = U_a[:, :r_init] * np.sqrt(s_a[:r_init])
B  = np.zeros((p2, RANK)); B[:, :r_init] = Vt_a[:r_init].T * np.sqrt(s_a[:r_init])

# V₁: unconstrained; λ₁ = ‖V₁‖_F · λ̃₁.
# Initialise ‖V₁‖_F = lam1_ref, λ̃₁ = 1  →  λ₁ = lam1_ref.
# Use the rank-1 direction (u₁ ⊗ v₁) of Ȳ for V₁.
_u1 = U_a[:, 0]; _v1 = Vt_a[0, :]
V1  = lam1_ref * np.outer(_u1, _v1)          # ‖V₁‖_F = lam1_ref (rank-1)
V2  = np.arctanh(np.sign(theta_init) * 0.999)

lam2   = float(LAM2_FIXED)   # fixed; not sampled
sigma2 = float(sigma**2)

theta  = A @ B.T
lam1   = approx_op_norm(V1)                   # λ₁ = ‖V₁‖_op ≈ lam1_ref
v1     = V1
v2     = lam2 * np.tanh(V2)
tau    = update_tau(theta, lam2, alpha_l1, rng)

# Step sizes
step_scale = 0.5   # log-scale step for ‖V₁‖_F
step_V1    = 0.01  # per-row RW step for V₁ direction; will be adapted
step_V2    = 0.10

# ─────────────────────────────────────────────────────────────────────────────
# Gibbs sampler
# ─────────────────────────────────────────────────────────────────────────────
samples   = dict(lam1=[], sigma2=[], theta=[])
acc_hist  = dict(scale=[], V1=[], V2=[])

print(f"Gibbs  (α_nuc={alpha}, α_l1={alpha_l1}, λ₂={lam2:.2f} fixed, RANK={RANK}, warmup={N_WARMUP}, samples={N_SAMP}) …\n")
t0 = time.time()

for it in range(N_WARMUP + N_SAMP):

    # 1. τ — InvGaussian data augmentation for ‖θ‖₁
    tau = update_tau(theta, lam2, alpha_l1, rng)

    # 2. A rows — exact Gaussian (batch)
    A     = update_A(Y, A, B, tau, v1, v2, sigma2, lam1, alpha, alpha_l1, S, rng)
    theta = A @ B.T

    # 3. B cols — exact Gaussian (batch); refresh τ for updated θ
    tau   = update_tau(theta, lam2, alpha_l1, rng)
    B     = update_B(Y, A, B, tau, v1, v2, sigma2, lam1, alpha, alpha_l1, S, rng)
    theta = A @ B.T

    # 4. σ² — exact InverseGamma
    sigma2 = update_sigma2(Y, theta, S, rng)

    # 5a. V₁ scale — log-scale MH on ‖V₁‖_F (direction fixed)
    V1, lam1, asc = update_V1_scale(V1, A, B, theta, v2, alpha, step_scale, rng)
    acc_hist['scale'].append(asc)

    # 5b. V₁ direction — row-wise RW MH (unconstrained)
    V1, aV1 = update_V1_rows_rw(V1, A, B, theta, v2, alpha, step_V1, rng)
    acc_hist['V1'].append(aV1)
    v1   = V1
    lam1 = approx_op_norm(V1)

    # 6. V₂ — element-wise vectorised MH  (λ₂ fixed; only direction sampled)
    V2, aV2 = update_V2(V2, v1, lam2, theta, alpha_l1, step_V2, rng)
    acc_hist['V2'].append(aV2)
    v2 = lam2 * np.tanh(V2)

    # ── Adapt step sizes (every 200 steps during warmup) ─────────────────────
    if it < N_WARMUP and it % 200 == 199:
        W = 200
        step_scale = adapt_step(np.mean(acc_hist['scale'][-W:]), step_scale)
        step_V1    = adapt_step(np.mean(acc_hist['V1'][-W:]),    step_V1)
        step_V2    = adapt_step(np.mean(acc_hist['V2'][-W:]),    step_V2)
    if it == N_WARMUP - 1:
        print(f"  [step_scale={step_scale:.3f}  step_V1={step_V1:.2e}  "
              f"step_V2={step_V2:.3f}]")

    # ── Collect post-warmup samples ───────────────────────────────────────────
    if it >= N_WARMUP:
        samples['lam1'].append(float(lam1))
        samples['sigma2'].append(float(sigma2))
        samples['theta'].append(theta.copy())

    if it % 500 == 0:
        gap0 = (0.5*lam1*(np.sum(A**2)+np.sum(B**2))
                + lam2*np.sum(np.abs(theta)) - np.sum((v1+v2)*theta))
        phase = "warmup" if it < N_WARMUP else "samp "
        print(f"  it={it:5d} [{phase}]  λ₁={lam1:.3f}  λ₂={lam2:.3f}  "
              f"σ²={sigma2:.4f}  gap={gap0:.2f}  t={time.time()-t0:.1f}s")

elapsed = time.time() - t0
print(f"\nTotal time: {elapsed:.1f}s  ({elapsed/(N_WARMUP+N_SAMP)*1000:.1f} ms/iter)")

# ─────────────────────────────────────────────────────────────────────────────
# Diagnostics
# ─────────────────────────────────────────────────────────────────────────────
lam1_s = np.array(samples['lam1'])
sig2_s  = np.array(samples['sigma2'])
theta_s = np.stack(samples['theta'], axis=0)   # (N_SAMP, p1, p2)
theta_m = theta_s.mean(axis=0)

err_gs   = np.linalg.norm(theta_m    - theta0, 'fro')
err_admm = np.linalg.norm(theta_admm - theta0, 'fro')
err_Y    = np.linalg.norm(Y          - theta0, 'fro')
sv_m     = np.linalg.svd(theta_m, compute_uv=False)

print(f"\n  ‖Y − θ₀‖_F          = {err_Y:.4f}")
print(f"  ‖ADMM(Y) − θ₀‖_F    = {err_admm:.4f}")
print(f"  ‖E[θ|Y] − θ₀‖_F     = {err_gs:.4f}")
print(f"  E[θ|Y]: eff. rank={int((sv_m>1e-3).sum())},  "
      f"sparsity={float((np.abs(theta_m)<1e-3).mean()):.1%}")
print(f"  λ₁=‖V₁‖_op:  mean={lam1_s.mean():.3f}, std={lam1_s.std():.3f}  (ref={lam1_ref})")
print(f"  λ₂ fixed = {lam2:.2f}")
print(f"  σ²:  mean={sig2_s.mean():.4f}, std={sig2_s.std():.4f}  (true={sigma**2:.4f})")

# ESS via integrated autocorrelation time
def ess_iat(x):
    n  = len(x); x = x - x.mean()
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
print(f"  sigma2: {ess_iat(sig2_s):.1f}")
print(f"  theta:  min={theta_ess.min():.1f},  "
      f"median={np.median(theta_ess):.1f},  max={theta_ess.max():.1f}")

print(f"\nAcceptance rates (post-warmup):")
for k in ('scale', 'V1', 'V2'):
    print(f"  {k:5s}: {np.mean(acc_hist[k][-N_SAMP:]):.3f}")

# ─────────────────────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────────────────────

# ── Trace + ACF ──────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 2, figsize=(12, 8))
ri, ci = 2, 2   # a non-zero entry of θ₀
scalar_chains = [
    (r'$\lambda_1$', lam1_s),
    (r'$\sigma^2$',  sig2_s),
    (rf'$\theta_{{{ri},{ci}}}$', theta_s[:, ri, ci]),
]
for row, (name, chain) in enumerate(scalar_chains):
    ax_tr, ax_ac = axes[row]
    ax_tr.plot(chain, lw=0.4, color='steelblue')
    ax_tr.axhline(chain.mean(), color='crimson', lw=0.8, ls='--')
    ax_tr.set_ylabel(name); ax_tr.spines[['top','right']].set_visible(False)

    n = len(chain); x = chain - chain.mean()
    ac = np.correlate(x, x, 'full')[n-1:]; ac /= max(ac[0], 1e-30)
    nlags = min(80, n//2)
    ax_ac.bar(range(nlags), ac[:nlags], width=1., color='#4CAF50', alpha=0.7)
    ax_ac.axhline(0, color='k', lw=0.5)
    ax_ac.axhline(1.96/n**0.5, color='r', lw=0.7, ls='--')
    ax_ac.set_ylabel('ACF'); ax_ac.spines[['top','right']].set_visible(False)

axes[0,0].set_title('Trace');  axes[0,1].set_title('ACF')
axes[-1,0].set_xlabel('iteration'); axes[-1,1].set_xlabel('lag')
fig.suptitle(rf'Gibbs diagnostics  ($\alpha_\mathrm{{nuc}}={alpha}$, $\alpha_\ell={alpha_l1}$, init=$\bar Y$)', fontsize=12)
fig.tight_layout()
p = os.path.join(PLOTS_DIR, 'sim_nuclear_l1_gibbs_trace.pdf')
fig.savefig(p, bbox_inches='tight')
fig.savefig(p.replace('.pdf','.png'), dpi=150, bbox_inches='tight')
print(f'\nSaved {p}')
plt.close(fig)

# ── Heatmaps ──────────────────────────────────────────────────────────────────
vmax  = max(np.abs(theta0).max(), np.abs(theta_m).max())
mats  = [theta0, theta_m]
titles= [r'True $\theta_0$', r'$E[\theta|\bar Y]$ Gibbs']
fig2, axes2 = plt.subplots(1, 2, figsize=(9, 5))
for ax, mat, ttl in zip(axes2, mats, titles):
    im = ax.imshow(mat, aspect='auto', vmin=-vmax, vmax=vmax, cmap='RdBu_r')
    ax.set_title(ttl, fontsize=12)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig2.suptitle(
    rf'Gibbs posterior mean  '
    rf'($\hat\lambda_1={lam1_s.mean():.2f},\;\lambda_2={lam2:.2f}\text{{(fixed)}},\;'
    rf'\alpha_\mathrm{{nuc}}={alpha},\;\alpha_\ell={alpha_l1}$)',
    fontsize=12)
fig2.tight_layout()
p2 = os.path.join(PLOTS_DIR, 'sim_nuclear_l1_gibbs_heatmap.pdf')
fig2.savefig(p2, bbox_inches='tight')
fig2.savefig(p2.replace('.pdf','.png'), dpi=150, bbox_inches='tight')
print(f'Saved {p2}')
plt.close(fig2)

# ── Posterior of λ₁, σ²  (λ₂ is fixed)  ────────────────────────────────────
fig3, (ax3a, ax3c) = plt.subplots(1, 2, figsize=(9, 4))
for ax, s, name, ref, color in [
        (ax3a, lam1_s, r'$\lambda_1$', lam1_ref, 'steelblue'),
        (ax3c, sig2_s, r'$\sigma^2$',  sigma**2, '#4CAF50')]:
    ax.hist(s, bins=40, color=color, alpha=0.7, density=True)
    ax.axvline(ref,      color='k',       lw=1.5, ls='--', label=f'ref {ref:.2f}')
    ax.axvline(s.mean(), color='crimson', lw=1.5, ls='-',
               label=f'mean {s.mean():.3f}')
    ax.set_xlabel(name, fontsize=12); ax.legend(fontsize=9)
    ax.spines[['top','right']].set_visible(False)
fig3.suptitle(rf'Posterior hyperparameters — Gibbs  ($\alpha_\mathrm{{nuc}}={alpha},\;\lambda_2={lam2:.2f}$ fixed)', fontsize=12)
fig3.tight_layout()
p3 = os.path.join(PLOTS_DIR, 'sim_nuclear_l1_gibbs_lam.pdf')
fig3.savefig(p3, bbox_inches='tight')
fig3.savefig(p3.replace('.pdf','.png'), dpi=150, bbox_inches='tight')
print(f'Saved {p3}')
plt.close(fig3)

# ── Posterior distribution of singular values of θ (violin plot) ─────────────
# sv_s[s, k] = k-th singular value of the s-th posterior draw of θ
sv_s = np.linalg.svd(theta_s, compute_uv=False)   # (N_SAMP, min(p1,p2))
sv0  = np.linalg.svd(theta0,  compute_uv=False)   # true singular values

n_show = int((sv0 > 1e-3).sum()) + 3   # show a few beyond the true rank
n_show = min(n_show, sv_s.shape[1])

fig4, ax4 = plt.subplots(figsize=(8, 4))
parts = ax4.violinplot([sv_s[:, k] for k in range(n_show)],
                       positions=range(1, n_show + 1),
                       showmedians=True, showextrema=False)
for pc in parts['bodies']:
    pc.set_facecolor('steelblue'); pc.set_alpha(0.6)
parts['cmedians'].set_color('steelblue'); parts['cmedians'].set_linewidth(1.5)

# True and posterior-mean singular values
ax4.scatter(range(1, n_show + 1), sv0[:n_show],
            color='red', zorder=5, s=50, marker='D', label=r'$\rho_k(\theta_0)$')
ax4.scatter(range(1, n_show + 1), sv_m[:n_show],
            color='black', zorder=5, s=50, marker='o', label=r'$\rho_k(\bar\theta)$')

ax4.set_xticks(range(1, n_show + 1))
ax4.set_xticklabels([rf'$\rho_{k+1}$' for k in range(n_show)], fontsize=11)
ax4.set_ylabel('singular value')
ax4.legend(fontsize=9)
ax4.spines[['top', 'right']].set_visible(False)
fig4.suptitle(rf'Posterior singular values of $\theta$  ($\alpha={alpha}$, {N_SAMP} samples)',
              fontsize=12)
fig4.tight_layout()
p4 = os.path.join(PLOTS_DIR, 'sim_nuclear_l1_gibbs_sv.pdf')
fig4.savefig(p4, bbox_inches='tight')
fig4.savefig(p4.replace('.pdf','.png'), dpi=150, bbox_inches='tight')
print(f'Saved {p4}')
plt.close(fig4)
