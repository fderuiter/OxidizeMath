# Canonical Mathematical Specification: `engine_opt`

Canonical governing equations, bibliography references, stability bounds, and validity domains for [`crates/02_engines/engine_opt`](../../crates/02_engines/engine_opt/README.md) (`spec:engine_opt_v1`), linked to [`papers/references.bib`](../../papers/references.bib).

## 1. Curve Fitting & Nonlinear Least Squares (`fit`)

### Governing Equations

Polynomial regression (`FitModel::Linear`, `Quadratic`, `Cubic`, `Quartic`) solves the linear least-squares problem $\min_{\boldsymbol{\theta}} \|A \boldsymbol{\theta} - \mathbf{y}\|_2^2$ via streaming Givens-rotation QR factorization over a fixed-size upper-triangular factor $R$. Nonlinear regression (`Exponential`, `Power`, `Logarithmic`, `Sigmoid`, `Gaussian`, `Rational`) minimizes $\frac{1}{2} \|\mathbf{r}(\boldsymbol{\theta})\|_2^2$ via damped Levenberg-Marquardt updates:

$$
\bigl(J_k^T J_k + \lambda_k \operatorname{diag}(J_k^T J_k + \varepsilon I)\bigr)\Delta \boldsymbol{\theta}_k = -J_k^T \mathbf{r}(\boldsymbol{\theta}_k)
$$

### Citations

- Literature: Levenberg, K. (1944), *A Method for the Solution of Certain Non-Linear Problems in Least Squares*, *Quarterly of Applied Mathematics* 2(2), 164–168, DOI: `10.1090/qam/10666`; Marquardt, D. W. (1963), *An Algorithm for Least-Squares Estimation of Nonlinear Parameters*, *SIAM J. Appl. Math.* 11(2), 431–441, DOI: `10.1137/0111030`.
- BibTeX anchor: [`papers/references.bib`](../../papers/references.bib).

### Stability

Streaming Givens rotations avoid forming normal equations $A^T A$ and preserve condition number $\kappa(A)$ rather than $\kappa(A)^2$. Levenberg-Marquardt adapts $\lambda_k$ multiplicatively on trial-step acceptance/rejection, guaranteeing monotonic residual reduction with zero heap allocations.

### Domain of Validity

Requires finite $(x_i, y_i)$ samples with sample count $n \ge p$ (number of model parameters), non-degenerate predictor support for polynomial degree $d \in \{1, 2, 3, 4\}$, and strictly positive domain values where required by `Logarithmic` ($x_i > 0$) or `Power` ($x_i > 0, y_i > 0$) seed estimators.

```rust
use oxidizemath::fit::{FitModel, fit_model};

let xs = [0.0_f64, 1.0, 2.0, 3.0];
let ys = [1.0_f64, 3.0, 5.0, 7.0];
let fit = fit_model(&(&xs[..], &ys[..]), FitModel::Linear, false).expect("linear fit");
assert!((fit.eval(2.5) - 6.0).abs() < 1e-12);
assert!(fit.r_squared > 0.999_999);
```

## 2. Optimal Control, Box-Projected `iLQR`, `MPC`, and Almgren-Chriss Execution (`ilqr`, `mpc`, `almgren_chriss`)

### Governing Equations

Discrete-time finite-horizon optimal control minimizes stage and terminal cost subject to nonlinear dynamics and box input constraints $\mathbf{u}_t \in [\mathbf{u}_{\min}, \mathbf{u}_{\max}]$:

$$
\min_{\mathbf{u}_{0:N-1}} \phi(\mathbf{x}_N) + \sum_{t=0}^{N-1} \ell(\mathbf{x}_t, \mathbf{u}_t) \quad \text{s.t.} \quad \mathbf{x}_{t+1} = f(\mathbf{x}_t, \mathbf{u}_t)
$$

Backward Riccati sweeps factor regularized control Hessians $Q_{uu} + \mu I$ via `engine_linalg::cholesky_solve` with projected-Newton active-set clamping and Armijo backtracking line search. Multi-period Almgren-Chriss liquidation minimizes expected temporary-impact cost plus $\lambda$-weighted variance $\sum_k \bigl(\eta n_k^2 / \tau + \lambda \sigma^2 \tau x_k^2\bigr)$ with closed-form hyperbolic-sine benchmark $x_k = X_0 \sinh(\kappa(T - t_k)) / \sinh(\kappa T)$.

### Citations

- Literature: Tassa, Y., Mansard, N., & Todorov, E. (2014), *Control-Limited Differential Dynamic Programming*, *ICRA*, DOI: `10.1109/ICRA.2014.6907001`; Almgren, R. & Chriss, N. (2001), *Optimal Execution of Portfolio Transactions*, *Journal of Risk* 3(2), 5–39, DOI: `10.21314/JOR.2001.041`.

### Stability

Levenberg-Marquardt regularization $\mu > 0$ on $Q_{uu}$ ensures positive-definite Cholesky factorizations during backward sweeps; Armijo line search over feasible box projections enforces strict cost descent on every accepted iteration inside caller-owned `ScalarWorkspace` buffers.

### Domain of Validity

Requires finite dynamics/cost evaluations, $u_{\min,j} \le u_{\max,j}$, positive volatility/impact parameters ($\sigma > 0, \eta > 0, \lambda \ge 0, T > 0$) for Almgren-Chriss, and scratch workspace length at least `ilqr_workspace_len`, `mpc_workspace_len`, or `almgren_chriss_workspace_len`.

## 3. Dynamic Programming, 1D Mean-Field Games & Nash Equilibria (`dp`, `mfg`, `nash`)

### Governing Equations

Finite-horizon backward induction and infinite-horizon Howard policy iteration solve the Bellman optimality equation:

$$
V^\star(s) = \max_{a \in \mathcal{A}} \left\{ r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V^\star(s') \right\}
$$

evaluating exact policy values $(I - \gamma P_\pi) V_\pi = r_\pi$ via `engine_linalg::lu_solve`. One-dimensional Achdou-Capuzzo-Dolcetta Mean-Field Games couple backward Hamilton-Jacobi-Bellman and forward Fokker-Planck equations with monotone Engquist-Osher numerical Hamiltonians and Mann damping $m^{(k+1)} = (1 - \omega) m^{(k)} + \omega \mathcal{T}(m^{(k)})$. Bimatrix and polymatrix game solvers compute Nash equilibria via lexicographic Lemke-Howson complementary pivoting and `CFR+` regret matching.

### Citations

- Literature: Howard, R. A. (1960), *Dynamic Programming and Markov Processes*, MIT Press; Achdou, Y. & Capuzzo-Dolcetta, I. (2010), *Mean Field Games: Numerical Methods*, *SIAM J. Numer. Anal.* 48(3), 1136–1162, DOI: `10.1137/090758477`; Lemke, C. E. & Howson, J. T. (1964), *Equilibrium Points of Bimatrix Games*, *SIAM J. Appl. Math.* 12(2), 413–423, DOI: `10.1137/0112033`; Tammelin, O. (2014), *Solving Large Imperfect Information Games Using CFR+*, `arXiv:1407.5042`.

### Stability

Discount factor $\gamma \in [0, 1)$ guarantees strict diagonal dominance of $I - \gamma P_\pi$ and monotonic Howard policy improvement; adaptive CFL substeps preserve non-negativity and unit mass of $m$ down to zero viscosity $\nu = 0$; `CFR+` regret clamping ensures $O(T^{-1/2})$ exploitability decay with zero heap allocations.

### Domain of Validity

Requires stochastic transition rows ($\sum_{s'} P(s' \mid s, a) = 1, P \ge 0$), $\gamma \in [0, 1)$ for infinite-horizon DP, non-negative viscosity $\nu \ge 0$ and Mann weight $\omega \in (0, 1]$ for `mfg`, finite payoff tables for `nash`, and scratch buffers sized by the corresponding `*_workspace_len` helpers.
