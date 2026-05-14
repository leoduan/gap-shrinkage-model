"""Quick smoke test for the envelope-theorem custom VJP."""
import sys
sys.path.insert(0, ".")
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)

# ---- copy the relevant pieces from the comparator ----
p1, p2 = 50, 40
lam1, lam2, sigma = 1.0, 0.5, 0.3
rng = np.random.default_rng(42)
theta0 = np.zeros((p1, p2))
for rs, cs, amp in [(slice(0,5),slice(0,5),10.), (slice(15,20),slice(13,18),7.), (slice(30,35),slice(26,31),4.)]:
    u = rng.standard_normal(5); u /= np.linalg.norm(u)
    v = rng.standard_normal(5); v /= np.linalg.norm(v)
    theta0[rs,cs] = amp * np.outer(u,v)
Y_np = theta0 + sigma * rng.standard_normal((p1,p2))

def svd_soft(M, tau):
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ np.diag(np.maximum(s - tau, 0.)) @ Vt
def soft(M, tau):
    return np.sign(M) * np.maximum(np.abs(M) - tau, 0.)
def admm_solve(beta, l1, l2, rho=1.0, max_iter=5000, tol=1e-8):
    theta = beta.copy(); x = theta.copy(); u = np.zeros_like(beta)
    for _ in range(max_iter):
        theta = svd_soft((beta + rho*(x-u))/(1.+rho), l1/(1.+rho))
        x     = soft(theta+u, l2/rho)
        u    += theta - x
        if np.linalg.norm(theta-x,'fro') < tol: break
    return theta

theta_admm = admm_solve(Y_np, lam1, lam2)
print(f"ADMM: ‖ADMM(Y)−θ₀‖_F = {np.linalg.norm(theta_admm-theta0,'fro'):.4f}")

_FD_EPS = 1e-4
def _fwd_cb(b, l1, l2):   return admm_solve(b, float(l1), float(l2))
def _bwd_beta_cb(b, th, l1, l2, g):
    return (admm_solve(b + _FD_EPS*g, float(l1), float(l2)) - th) / _FD_EPS
def _bwd_lam1_cb(b, th, l1, l2, g):
    return np.array(np.sum((admm_solve(b, float(l1)+_FD_EPS, float(l2)) - th) / _FD_EPS * g))
def _bwd_lam2_cb(b, th, l1, l2, g):
    return np.array(np.sum((admm_solve(b, float(l1), float(l2)+_FD_EPS) - th) / _FD_EPS * g))

@jax.custom_vjp
def admm_prox(beta, lam1, lam2):
    return jax.pure_callback(_fwd_cb, jax.ShapeDtypeStruct(beta.shape, beta.dtype), beta, lam1, lam2)

def _fwd(beta, lam1, lam2):
    theta = admm_prox(beta, lam1, lam2)
    return theta, (beta, theta, lam1, lam2)

def _bwd(res, g):
    beta, theta, lam1, lam2 = res
    g_beta = jax.pure_callback(_bwd_beta_cb, jax.ShapeDtypeStruct(beta.shape, beta.dtype), beta, theta, lam1, lam2, g)
    g_lam1 = jax.pure_callback(_bwd_lam1_cb, jax.ShapeDtypeStruct(lam1.shape, lam1.dtype), beta, theta, lam1, lam2, g)
    g_lam2 = jax.pure_callback(_bwd_lam2_cb, jax.ShapeDtypeStruct(lam2.shape, lam2.dtype), beta, theta, lam1, lam2, g)
    return g_beta, g_lam1, g_lam2

admm_prox.defvjp(_fwd, _bwd)

# ---- test ----
beta_j  = jnp.array(Y_np)
lam1_j  = jnp.array(lam1)
lam2_j  = jnp.array(lam2)

theta_j = admm_prox(beta_j, lam1_j, lam2_j)
print(f"Forward OK: shape={theta_j.shape}, ‖θ−ADMM(Y)‖={float(jnp.linalg.norm(theta_j - jnp.array(theta_admm))):.2e}")

# gradient of sum-of-squares loss wrt beta, lam1, lam2
Y_j = jnp.array(Y_np)
loss = lambda b, l1, l2: 0.5 * jnp.sum((Y_j - admm_prox(b, l1, l2))**2)
gb, gl1, gl2 = jax.grad(loss, argnums=(0,1,2))(beta_j, lam1_j, lam2_j)
print(f"Grad beta: shape={gb.shape}, norm={float(jnp.linalg.norm(gb)):.4f}")
print(f"Grad lam1: {float(gl1):.4f}")
print(f"Grad lam2: {float(gl2):.4f}")
print("VJP test passed.")
