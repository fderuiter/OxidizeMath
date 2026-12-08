# Canonical Mathematical Specification: `domain_economics`

Canonical governing equations, bibliography references, stability bounds, and validity domains for [`crates/03_domains/domain_economics`](../../crates/03_domains/domain_economics/README.md).

## 1. Econometrics (`economics::econometrics`)

### Governing Equations

Ordinary Least Squares solves $\hat{\beta} = \arg\min_\beta \|y - X\beta\|_2^2$ via QR/SVD with sandwich covariance $\widehat{\mathrm{Cov}}(\hat{\beta}) = (X^T X)^{-1} \hat{\Omega} (X^T X)^{-1}$ supporting `HC0`–`HC3` and Newey-West Bartlett-kernel `HAC`. Instrumental variables `2SLS` projects $\hat{X} = P_Z X$ and solves $\hat{\beta}_{\mathrm{2SLS}} = (\hat{X}^T \hat{X})^{-1}\hat{X}^T y$; two-step efficient `GMM` minimizes $g_n(\beta)^T \hat{S}^{-1} g_n(\beta)$ with Hansen $J = n g_n(\hat{\beta})^T \hat{S}^{-1} g_n(\hat{\beta})$.

### Citations

- White, H. (1980), *A Heteroskedasticity-Consistent Covariance Matrix Estimator*, *Econometrica* 48(4), 817–838.
- Newey, W. K. & West, K. D. (1987), *A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix*, *Econometrica* 55(3), 703–708.
- Hansen, L. P. (1982), *Large Sample Properties of Generalized Method of Moments Estimators*, *Econometrica* 50(4), 1029–1054.
- Lambert, D. (1992), *Zero-Inflated Poisson Regression*, *Technometrics* 34(1), 1–14.

### Stability

All least-squares solves route through Tier 2 `engine_linalg::qr_or_svd_solve` over `SolverWorkspace`.

### Domain of Validity

Requires finite observations with $n > k$, full column rank for $X$ and $Z$, and $m \ge k$ instruments for `2SLS`/`GMM`.

## 2. Time Series (`economics::time_series`)

### Governing Equations

`VAR(p)` estimates $y_t = c + \sum_{\ell=1}^p A_\ell y_{t-\ell} + u_t$, Cholesky `SVAR` orthogonalizes $\hat{\Sigma}_u = P P^T$ with impulse responses $\Theta_h = \Phi_h P$ and `FEVD`, and `GARCH(1,1)` filters $\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2$ via Gaussian QML.

### Citations

- Sims, C. A. (1980), *Macroeconomics and Reality*, *Econometrica* 48(1), 1–48.
- Bollerslev, T. (1986), *Generalized Autoregressive Conditional Heteroskedasticity*, *Journal of Econometrics* 31(3), 307–327.

### Stability

Cholesky factorization enforces symmetric positive-definiteness via `engine_linalg::cholesky_factor`; `GARCH(1,1)` enforces $\omega > 0, \alpha \ge 0, \beta \ge 0, \alpha + \beta < 1$.

### Domain of Validity

Requires $T > p + K p + 1$ for `VAR(p)` and $T \ge 10$ finite returns for `GARCH(1,1)`.

## 3. Macroeconomics (`economics::macroeconomics`)

### Governing Equations

Linear rational-expectations `DSGE` systems $A\,\mathbb{E}_t[x_{t+1}] = B x_t + C \varepsilon_t$ are factored via Tier 2 `engine_linalg::qz` ($Q^T B Z = S, Q^T A Z = T$) without inverting singular $A$, checking Blanchard & Kahn (1980) determinacy ($n_{\mathrm{unstable}} = n_{\mathrm{jump}}$). Discrete-time Aiyagari/`HANK` equilibria iterate Bellman policies via `engine_opt::dp` and stationary wealth distributions.

### Citations

- Blanchard, O. J. & Kahn, C. M. (1980), *The Solution of Linear Difference Models under Rational Expectations*, *Econometrica* 48(5), 1305–1311, DOI: `10.2307/1910572`.
- Klein, P. (2000), *Using the Generalized Schur Form to Solve a Multivariate Linear Rational Expectations Model*, *JEDC* 24(10), 1405–1423.
- Aiyagari, S. R. (1994), *Uninsured Idiosyncratic Risk and Aggregate Saving*, *QJE* 109(3), 659–684.

### Stability

Generalized Schur (`QZ`) orthogonal transformations guarantee backward stability $\|B - Q S Z^T\|_F \le \mathcal{O}(n \varepsilon \|B\|_F)$ even when $A$ is singular.

### Domain of Validity

Requires square finite matrices $A, B \in \mathbb{R}^{n \times n}$ with $0 \le n_{\mathrm{predetermined}} \le n$, and $\beta \in (0, 1)$, $\sigma > 0$ for Aiyagari/`HANK`.

## 4. Social Choice (`economics::social_choice`)

### Governing Equations

Condorcet pairwise matrices, Schulze widest-path beatpaths $p[i,j] = \max(p[i,j], \min(p[i,k], p[k,j]))$, Borda counts, IRV, Gale-Shapley deferred acceptance, and exact Shapley values $\phi_i(v) = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!(n-|S|-1)!}{n!}(v(S\cup\{i\}) - v(S))$.

### Citations

- Schulze, M. (2011), *A New Monotonic, Clone-Independent, Reversal Symmetric, and Condorcet-Consistent Single-Winner Election Method*, *Social Choice and Welfare* 36(2), 267–303.
- Gale, D. & Shapley, L. S. (1962), *College Admissions and the Stability of Marriage*, *American Mathematical Monthly* 69(1), 9–15.
- Shapley, L. S. (1953), *A Value for $n$-Person Games*, *Contributions to the Theory of Games* II.

### Stability

All voting and matching algorithms operate on exact integer counts and indices; Shapley values accumulate exact factorial weights for $n \le 20$.

### Domain of Validity

Requires non-empty valid ballot/preference profiles and $1 \le n \le 20$ players for exact bitmask Shapley values.
