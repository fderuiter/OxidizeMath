# Canonical Mathematical Specification: `engine_prob`

Canonical `#![no_std]` Tier 2 probability distributions, conjugate Bayesian inference, preallocated zero-allocation MCMC/NUTS/ADVI solvers, and optimal transport engine.

## 1. Special Functions & Distribution Families

All continuous and discrete log-densities, CDFs, quantiles, and deterministic samplers are implemented in `#![no_std]` Rust using `libm` and `math_commons::special_functions` (`ln_gamma`, `ln_beta`, `reg_lower_incomplete_gamma`, `reg_incomplete_beta`, `erf`, `erfc_inv`) with explicit `OxidizeRng` seeding.

### Continuous Distributions

- **Normal** $\mathcal{N}(\mu, \sigma^2)$:
  $$\ln f(x) = -\frac{1}{2}\ln(2\pi) - \ln\sigma - \frac{(x-\mu)^2}{2\sigma^2}, \qquad F(x) = \frac{1}{2}\operatorname{erfc}\!\left(-\frac{x-\mu}{\sigma\sqrt{2}}\right)$$
- **LogNormal** $\operatorname{LogNormal}(\mu, \sigma)$: $X = \exp(Z)$ for $Z \sim \mathcal{N}(\mu, \sigma^2)$ on $(0, \infty)$.
- **Student-$t$** $t_\nu$:
  $$\ln f(x) = \ln\Gamma\!\left(\frac{\nu+1}{2}\right) - \ln\Gamma\!\left(\frac{\nu}{2}\right) - \frac{1}{2}\ln(\nu\pi) - \frac{\nu+1}{2}\ln\!\left(1 + \frac{x^2}{\nu}\right)$$
- **Chi-Squared** $\chi^2_k = \operatorname{Gamma}(k/2, 1/2)$.
- **Beta** $\operatorname{Beta}(\alpha, \beta)$ on $[0, 1]$:
  $$\ln f(x) = (\alpha - 1)\ln x + (\beta - 1)\ln(1 - x) - \ln B(\alpha, \beta), \qquad F(x) = I_x(\alpha, \beta)$$
- **Gamma** $\operatorname{Gamma}(\alpha, \beta)$ (shape-rate) and **Exponential** $\operatorname{Exp}(\lambda) = \operatorname{Gamma}(1, \lambda)$:
  $$\ln f(x) = \alpha\ln\beta - \ln\Gamma(\alpha) + (\alpha - 1)\ln x - \beta x, \qquad F(x) = P(\alpha, \beta x)$$
- **Uniform** $\mathcal{U}(a, b)$ and **Weibull** $\operatorname{Weibull}(k, \lambda)$.
- **Generalized Pareto (GPD)** $G_{\xi,\sigma}(y) = 1 - (1 + \xi y/\sigma)_+^{-1/\xi}$ and **Generalized Extreme Value (GEV)** $H_{\mu,\sigma,\xi}(x) = \exp(-(1 + \xi (x-\mu)/\sigma)_+^{-1/\xi})$, switching smoothly to exponential/Gumbel limits when $|\xi| < 10^{-8}$.

### Discrete Distributions

- **Bernoulli**($p$), **Binomial**($n, p$), **Geometric**($p$), **Poisson**($\lambda$), **NegativeBinomial**($r, p$), **Zero-Inflated Poisson** ($\operatorname{ZIP}(\pi, \lambda)$), and **Categorical** (zero-alloc borrowed `&[f64]` and `alloc`-backed `CategoricalOwned`).

## 2. Conjugate Bayesian Models

1. **Beta-Binomial**: $\theta \sim \operatorname{Beta}(\alpha, \beta), k \mid \theta \sim \operatorname{Binomial}(n, \theta) \implies \theta \mid k \sim \operatorname{Beta}(\alpha + k, \beta + n - k)$.
2. **Gamma-Poisson**: $\lambda \sim \operatorname{Gamma}(\alpha, \beta), \sum k_i \mid \lambda \sim \operatorname{Poisson}(T\lambda) \implies \lambda \mid \mathbf{k} \sim \operatorname{Gamma}(\alpha + \sum k_i, \beta + T)$.
3. **Normal-Normal** (known $\sigma^2$): precision-weighted Gaussian posterior update.
4. **Normal-Inverse-Gamma** (unknown $\mu, \sigma^2$): exact marginal Student-$t$ posterior over $\mu$ and Student-$t$ posterior predictive.
5. **Dirichlet-Multinomial** (`DirichletMultinomial<const K: usize>`): stack-allocated $K$-category conjugate counts with closed-form log marginal likelihood via $\ln\Gamma$.

## 3. Zero-Allocation MCMC, HMC, NUTS & Mean-Field ADVI

All samplers operate strictly on caller-supplied output and scratch slices (`*_into`) with zero heap allocations verified under `VerifiedAllocator`:

- **Random-Walk Metropolis-Hastings** (`RandomWalkMh`): isotropic Gaussian proposals with log-space acceptance $\ln u < \ln\pi(q') - \ln\pi(q)$.
- **Hamiltonian Monte Carlo** (`hmc_sample_into`): symplectic Störmer-Verlet leapfrog integration of $H(q, p) = -\ln\pi(q) + \frac{1}{2}\|p\|_2^2$; supports analytic `LogDensityGrad` and optional `engine_symbolic::ReverseTape` (`TapeLogDensity` under `feature = "symbolic"`).
- **No-U-Turn Sampler** (`nuts_sample_into`): Hoffman & Gelman (2014) iterative tree doubling with U-turn termination $(q_+ - q_-) \cdot p_- < 0 \lor (q_+ - q_-) \cdot p_+ < 0$ and divergence guards.
- **Mean-Field ADVI** (`mean_field_advi_into`): reparameterized diagonal Gaussian variational inference $q_\phi(\theta) = \mathcal{N}(\mu, \operatorname{diag}(\exp(2\omega)))$ maximizing the ELBO via pathwise gradients.
- **Diagnostics** (`split_r_hat`, `effective_sample_size`, `summarize_chains`): Vehtari et al. (2021) split-chain $\hat{R}$ and initial positive sequence autocorrelation ESS.

## 4. Optimal Transport

- **Exact 1D Wasserstein-1**: $W_1(\mu, \nu) = \frac{1}{n}\sum_{i=1}^n |x_{(i)} - y_{(i)}|$ via zero-allocation in-place sorting (`wasserstein_1d_into`, `wasserstein_1d_f32_inplace`).
- **Log-Domain Sinkhorn-Knopp** (`sinkhorn_ot_into`): entropic OT $\min_{P \in \Pi(a,b)} \langle C, P \rangle + \varepsilon \mathrm{KL}(P \| a b^\top)$ stabilized in log space via log-sum-exp updates to prevent underflow for small $\varepsilon$.

## References

- Marsaglia & Tsang (2000), *A Simple Method for Generating Gamma Variables*, ACM TOMS 26(3), DOI: `10.1145/358407.358414`.
- Pickands (1975), *Statistical Inference Using Extreme Order Statistics*, Ann. Stat. 3(1), DOI: `10.1214/aos/1176343003`.
- Hoffman & Gelman (2014), *The No-U-Turn Sampler*, JMLR 15(1), 1593–1623.
- Kucukelbir et al. (2017), *Automatic Differentiation Variational Inference*, JMLR 18(14), 1–45.
- Vehtari et al. (2021), *Rank-Normalization, Folding, and Localization: An Improved $\hat{R}$*, Bayesian Analysis 16(2), DOI: `10.1214/20-BA1221`.
- Cuturi (2013), *Sinkhorn Distances: Lightspeed Computation of Optimal Transport*, NeurIPS 26.
