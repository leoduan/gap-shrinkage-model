# Simulation Spec: Gap-Shrinkage Prior

## Overview

The simulations should verify three claims from the paper:
1. **Statistical correctness**: Gap-shrinkage posterior concentrates near the exact projected prior posterior as $\alpha$ grows.
2. **Computational advantage**: Each MCMC iteration is cheaper because no iterative projection subroutine is needed.
3. **Competitive estimation accuracy**: Point estimates and credible intervals match or improve over standard competitors.

All experiments use NumPyro (NUTS). Report posterior mean MSE, 95% CI coverage, effective sample size per second (ESS/sec), and time per 1000 iterations.

---

## Output Structure

```
results/
  exp1/
    rep{i}_n{n}_p{p}_method{method}_alpha{alpha}.nc   # ArviZ InferenceData (NetCDF4)
  exp2/
    rep{i}_n{n}_method{method}_alpha{alpha}.nc
  exp3/
    rep{i}_n{n}_method{method}_alpha{alpha}.nc
  exp4/
    rep{i}_alpha{alpha}.nc
```

Each `.nc` file stores the full posterior samples via `arviz.to_netcdf()`, including:
- `posterior`: all sampled parameters
- `sample_stats`: divergences, tree depth, step size
- `observed_data`: the data used in that replicate (for reproducibility)
- A `attrs` dict with the run config (seed, n, p, alpha, method, wall-clock seconds)

---

## Experiment 1 — Sparse Regression via ℓ₁ Proximal Prior

### Goal
Show gap-shrinkage prior gives sparse-like inference without calling soft-threshold inside MCMC, matching horseshoe and ℓ₁-ball prior on estimation accuracy.

### Data generating process
```
n in {200}
p in {500}
X ~ N(0, I_{n x p})
theta_0: s=5 nonzero entries, drawn from Uniform({-4,-2,2,4})
Y ~ N(X theta_0, sigma^2 I),  sigma = 1
```

### Gap-shrinkage prior (Exp 1)
$$\sigma^2 \sim \mathrm{InvGamma}(0.1,\,0.1),\quad \lambda \sim \mathrm{Gamma}(1,\sigma),\quad \beta \sim \mathrm{Cauchy}(0,\,\sigma I_p)$$
$$u_j = \lambda\, u_j^{\mathrm{raw}},\quad u_j^{\mathrm{raw}} \sim \mathrm{Uniform}(-1,1) \;\Rightarrow\; u_j \in [-\lambda,\lambda]$$
$$\theta = \beta - u, \quad \text{gap} = \sum_j (\lambda - |u_j|)|\theta_j|, \quad Y \sim \mathcal{N}(X\theta,\,\sigma^2 I)$$
Fixed $\alpha = 1000$.

### Methods
| Label | Description |
|---|---|
| `gap-shrink` | Gap-shrinkage prior (Example 1 in paper), $\alpha = 1000$ |
| `l1ball` | ℓ₁-ball prior of Xu et al. (2023), exact soft-threshold inside MCMC |
| `horseshoe` | Horseshoe prior (Carvalho et al. 2009) |
| `bayes-lasso` | Bayesian LASSO |

### Sampler
- 1 chain × 2000 iterations, 1000 warmup per setting

### Metrics
- MSE: $\|\hat\theta - \theta_0\|_2^2$
- Support recovery: precision, recall at posterior median threshold 0.05
- 95% CI coverage of nonzero entries
- ESS/sec (min over coordinates)
- Time per 1000 draws

### Grid
20 simulation replications per $(n, p)$ configuration.

---

## Experiment 2 — Intersection of Convex Sets (Group Sparsity)

### Goal
Show gap-shrinkage prior for intersection of ℓ₂ balls (Example 3 from §2.1: group sparsity with support function $\sigma_{C_j}(u_j) = r_j\|u_j\|_2$) avoids Dykstra's algorithm inside MCMC.

### Data generating process
```
p = 60 (3 groups of 20)
n in {100, 300}
theta_0: 1 of 3 groups active (all others zero), nonzero group ~ N(0, I)
Y ~ N(X theta_0, I)
```

### Gap-shrinkage prior (Exp 2)
$$\sigma^2 \sim \mathrm{InvGamma}(0.1,\,0.1),\quad \lambda \sim \mathrm{Gamma}(1,\sigma),\quad \beta \sim \mathrm{Cauchy}(0,\,\sigma I_p)$$
$$u_j^{\mathrm{raw}} \sim \mathcal{N}(0, I_{|G_j|}),\quad u_j = \lambda\,\frac{\tanh(\|u_j^{\mathrm{raw}}\|)}{\|u_j^{\mathrm{raw}}\|}\,u_j^{\mathrm{raw}} \;\Rightarrow\; \|u_j\|_2 \le \lambda$$
$$\theta = \beta - u_{\mathrm{full}}, \quad \text{gap} = \sum_j (\lambda - \|u_j\|_2)\|\theta_{G_j}\|_2, \quad Y \sim \mathcal{N}(X\theta,\,\sigma^2 I)$$
Fixed $\alpha = 1000$.

### Methods
| Label | Description |
|---|---|
| `gap-shrink-group` | Gap-shrinkage prior for intersection of ℓ₂-balls, $\alpha = 1000$ |
| `exact-group-proj` | Exact group soft-threshold: $\theta_{G_j} = (1 - \lambda/\|\beta_{G_j}\|_2)_+\,\beta_{G_j}$; closed-form per group (groups disjoint) |
| `group-horseshoe` | Group horseshoe (Xu et al. 2016) |
| `group-lasso-bayes` | Bayesian group LASSO |

### Sampler
- 1 chain × 2000 iterations, 1000 warmup per setting

### Metrics
- Group-level support recovery (group included/excluded)
- MSE
- ESS/sec
- Iteration count ratio

---

## Experiment 3 — KL / Bregman Projection to Monotone Simplex

### Goal
Verify gap-shrinkage prior for Bregman projection (Example in §2.3 of paper: KL projection onto monotone probability simplex).

### Data generating process
```
p = 10 (categorical outcome)
n in {50}
theta_0 in Delta^{p-1}: sorted probability vector (monotone increasing)
  drawn by sorting Dirichlet(1,...,1) and then normalizing
Y_i ~ Categorical(theta_0),  i = 1,...,n
```

### Gap-shrinkage prior (Exp 3)
Same hyperprior structure as Exp 1–2 ($\sigma^2$, $\lambda$, $\beta \sim \mathrm{Cauchy}$), with $u$ parameterized in the dual of the KL-Bregman projection cone; $\alpha = 1000$ fixed.

### Methods
| Label | Description |
|---|---|
| `gap-shrink-kl` | Gap-shrinkage prior for KL Bregman projection (paper Example 3), $\alpha = 1000$ |
| `exact-kl-proj` | Exact KL projection prior; projection computed via Dykstra's algorithm for Bregman projections (alternating between $\Delta^{p-1}$ and monotone cone $C_0$) |
| `dirichlet-mono` | Dirichlet prior with sorted order-statistics reparametrization |
| `mle-isotonic` | Plug-in isotonic regression MLE (frequentist baseline) |

### Sampler
- 1 chain × 2000 iterations, 1000 warmup per setting

### Metrics
- KL divergence: $\mathrm{KL}(\theta_0 \| \hat\theta)$
- 95% CI coverage per coordinate
- ESS/sec

---

## Experiment 4 — Sensitivity to α

### Goal
Study how the gap-shrinkage parameter $\alpha$ affects (a) closeness to exact projected posterior, (b) MCMC efficiency.

### Design
Use Experiment 1 with $n=200$, $p=50$ fixed.
Vary $\alpha \in \{100, 500, 1000, 2000, 5000, 10000, n, 5n\}$.

For each $\alpha$:
- Compute TV distance between gap-shrinkage posterior and exact projected-prior posterior (approximated via long exact chain).
- Record ESS/sec and time per 1000 draws.

### Sampler
- 1 chain × 2000 iterations, 1000 warmup per setting

### Expected pattern
TV distance should decrease as $\alpha \uparrow$, while ESS/sec may decrease (stiffer posterior). The "sweet spot" balances accuracy vs. mixing. Overlay with theoretical $O(\alpha_n^{-1/2})$ approximation rate.

---

## Implementation Notes

### Software
- All samplers: NumPyro (NUTS/HMC)
- Exact projected-prior baselines: inner projection loop implemented in JAX (jit-compiled) to be fair — Dykstra's / ADMM unrolled for a fixed number of iterations
- Parallelization: 50 reps per setting via `joblib` or `vmap` over seeds

### Reproducibility
- Set global seed per experiment (seed = experiment number × 1000 + rep index)
- Full chain samples saved to `results/` as ArviZ NetCDF4 (`.nc`) files — one file per replicate/method/setting
- `attrs` in each file record all run metadata (seed, config, wall-clock time)
- $\alpha$ is fixed per experiment; no data-adaptive selection in Exps 1–3

### Tables / Figures
- **Table 1**: Exp 1 — MSE, coverage, ESS/sec by $(n, p, \text{method})$
- **Figure 1**: Exp 5 — TV distance and ESS/sec vs. $\alpha$ on same axes
- **Figure 2**: Exp 2 or 3 — Posterior mean estimates vs. truth, one representative run
