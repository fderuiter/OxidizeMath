# Canonical Mathematical Specification: `domain_finance`

Canonical governing equations, bibliography references, stability bounds, and validity domains for [`crates/03_domains/domain_finance`](../../crates/03_domains/domain_finance/README.md), linked to peer-reviewed quantitative finance, optimal wagering, and competitive rating literature.

## 1. Markowitz Mean-Variance Portfolio Optimization (`finance::portfolio`)

### Governing Equations

Given expected asset returns $\boldsymbol{\mu} \in \mathbb{R}^n$ and positive-definite covariance matrix $\Sigma \in \mathbb{R}^{n \times n}$, Markowitz mean-variance optimization minimizes portfolio variance $\frac{1}{2}\mathbf{w}^\top \Sigma \mathbf{w}$ subject to $\mathbf{1}^\top \mathbf{w} = 1$, target return $\boldsymbol{\mu}^\top \mathbf{w} = \mu^*$, and optional long-only box constraints $w_i \ge 0$, with linear solves routed through `engine_linalg::cholesky_factor`:

$$
\min_{\mathbf{w} \in \mathbb{R}^n} \frac{1}{2} \mathbf{w}^\top \Sigma \mathbf{w}
\quad \text{s.t.} \quad
\mathbf{1}^\top \mathbf{w} = 1,\;
\boldsymbol{\mu}^\top \mathbf{w} = \mu^*,\;
\mathbf{w} \ge \mathbf{0}
$$

### Citations

- Markowitz, H. (1952), *Portfolio Selection*, *The Journal of Finance* 7(1), 77–91, DOI: `10.1111/j.1540-6261.1952.tb01525.x`.
- Sharpe, W. F. (1966), *Mutual Fund Performance*, *The Journal of Business* 39(1), 119–138, DOI: `10.1086/294846`.

### Stability

Covariance solves use `engine_linalg::cholesky_factor` and `engine_linalg::cholesky_solve_factored` over caller-provided stack workspaces with zero heap allocations, rejecting non-positive-definite matrices via `PortfolioError::NotPositiveDefinite`.

### Domain of Validity

Requires $1 \le n \le 12$ assets, finite expected returns, symmetric positive-definite covariance $\Sigma \succ 0$, and finite risk-free rate $r_f$.

## 2. Kelly Criterion, Black-Scholes-Merton, Copulas & Market Pricing

### Governing Equations

Continuous-time option valuation (`finance::black_scholes`) evaluates European call and put prices and analytical Greeks; Gaussian copula dependence (`finance::copula`) factors correlation matrices via `engine_linalg::cholesky_semidefinite`; Kelly sizing (`finance::kelly`) maximizes expected log-wealth $\mathbb{E}[\ln(1 + \mathbf{f}^\top \mathbf{r})]$; and market pricing (`finance::market_pricing`) removes bookmaker overround across multiplicative, additive, power, and Shin models:

$$
C = S \Phi(d_1) - K e^{-rT} \Phi(d_2), \qquad
f^* = \arg\max_{\mathbf{f}} \mathbb{E}\bigl[\ln(1 + \mathbf{f}^\top \mathbf{r})\bigr], \qquad
C_{\mathbf{R}}(u_1, \dots, u_d) = \Phi_{\mathbf{R}}\bigl(\Phi^{-1}(u_1), \dots, \Phi^{-1}(u_d)\bigr)
$$

### Citations

- Black, F. & Scholes, M. (1973), *The Pricing of Options and Corporate Liabilities*, *Journal of Political Economy* 81(3), 637–654, DOI: `10.1086/260062`.
- Kelly, J. L. (1956), *A New Interpretation of Information Rate*, *Bell System Technical Journal* 35(4), 917–926, DOI: `10.1002/j.1538-7305.1956.tb03809.x`.
- Glickman, M. E. (2012), *Example of the Glicko-2 System*, Boston University Technical Report.
- Elo, A. E. (1978), *The Rating of Chessplayers, Past and Present*, Arco Publishing.

### Stability

All Cholesky factorizations (`kelly`, `copula`, `portfolio`) delegate to `#![no_std]` `engine_linalg` kernels with strict diagonal positivity and PSD clamping safeguards.

### Domain of Validity

Requires strictly positive spot, strike, volatility, and time to expiry ($S, K, \sigma, T > 0$), decimal odds $O > 1$, probabilities $p \in [0, 1]$, and valid symmetric correlation matrices with unit diagonal.
