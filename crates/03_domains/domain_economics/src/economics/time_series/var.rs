//! Vector Autoregression (`VAR(p)`), Cholesky-identified `SVAR` impulse response functions,
//! and Forecast-Error Variance Decompositions (`FEVD`).
// [cite:economics]

use crate::error::TimeSeriesError;
use engine_linalg::cholesky_factor;
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Fitted `VAR(p)` model $y_t = c + \sum_{\ell=1}^p A_\ell y_{t-\ell} + u_t$.
#[derive(Debug, Clone)]
pub struct VarEstimate {
    /// Number of endogenous variables $K$.
    pub k: usize,
    /// Lag order $p \ge 1$.
    pub lag_order: usize,
    /// Intercept vector $c$ (`K x 1`).
    pub intercept: DVector<f64>,
    /// Lag coefficient matrices $[A_1, \dots, A_p]$, each `K x K`.
    pub lag_matrices: Vec<DMatrix<f64>>,
    /// Residual covariance matrix $\hat{\Sigma}_u = \frac{1}{T_{\mathrm{eff}} - Kp - 1} U^T U$ (`K x K`).
    pub residual_cov: DMatrix<f64>,
    /// Effective sample size $T - p$.
    pub effective_obs: usize,
}

impl VarEstimate {
    /// Builds the `(K*p) x (K*p)` companion matrix $F$ for stability and IRF computation.
    #[must_use]
    pub fn companion_matrix(&self) -> DMatrix<f64> {
        let kp = self.k * self.lag_order;
        let mut comp = DMatrix::zeros(kp, kp);
        for (l, a_l) in self.lag_matrices.iter().enumerate() {
            for r in 0..self.k {
                for c in 0..self.k {
                    comp[(r, l * self.k + c)] = a_l[(r, c)];
                }
            }
        }
        if self.lag_order > 1 {
            let sub = self.k * (self.lag_order - 1);
            for i in 0..sub {
                comp[(self.k + i, i)] = 1.0;
            }
        }
        comp
    }
}

/// Estimates a `VAR(p)` model on `data` (`T x K`, rows are time periods) via equation-by-equation OLS.
pub fn fit_var(data: &DMatrix<f64>, lag_order: usize) -> Result<VarEstimate, TimeSeriesError> {
    let (t_total, k) = data.shape();
    if lag_order == 0 || k == 0 {
        return Err(TimeSeriesError::InvalidParameter {
            name: "lag_order",
            value: lag_order as f64,
        });
    }
    let n_reg = 1 + k * lag_order;
    if t_total <= lag_order + n_reg {
        return Err(TimeSeriesError::InsufficientObservations {
            required: lag_order + n_reg + 1,
            actual: t_total,
        });
    }
    let t_eff = t_total - lag_order;
    let mut x = DMatrix::zeros(t_eff, n_reg);
    let mut y = DMatrix::zeros(t_eff, k);
    for row in 0..t_eff {
        let t = row + lag_order;
        x[(row, 0)] = 1.0;
        for lag in 1..=lag_order {
            for j in 0..k {
                x[(row, 1 + (lag - 1) * k + j)] = data[(t - lag, j)];
            }
        }
        for j in 0..k {
            y[(row, j)] = data[(t, j)];
        }
    }

    let xt = x.transpose();
    let xtx_inv = (&xt * &x).try_inverse().ok_or(TimeSeriesError::Linalg(
        engine_linalg::LinalgError::SingularMatrix,
    ))?;
    let b_hat = &xtx_inv * &(&xt * &y); // (1 + Kp) x K
    let resid = &y - &(&x * &b_hat);
    let df = (t_eff - n_reg) as f64;
    let residual_cov = (&resid.transpose() * &resid) / df;

    let intercept = DVector::from_slice(b_hat.row(0));
    let mut lag_matrices = Vec::with_capacity(lag_order);
    for lag in 0..lag_order {
        let block = DMatrix::from_fn(k, k, |r, c| b_hat[(1 + lag * k + c, r)]);
        lag_matrices.push(block);
    }

    Ok(VarEstimate {
        k,
        lag_order,
        intercept,
        lag_matrices,
        residual_cov,
        effective_obs: t_eff,
    })
}

/// Computes lower-triangular Cholesky impact matrix $P$ such that $P P^T = \hat{\Sigma}_u$.
fn cholesky_impact(cov: &DMatrix<f64>) -> Result<DMatrix<f64>, TimeSeriesError> {
    let k = cov.nrows();
    let mut a_row = vec![0.0_f64; k * k];
    for r in 0..k {
        for c in 0..k {
            a_row[engine_linalg::mat_idx(r, c, k)] = cov[(r, c)];
        }
    }
    let mut l_row = vec![0.0_f64; k * k];
    cholesky_factor(&a_row, &mut l_row, k)?;
    Ok(DMatrix::from_row_slice(k, k, &l_row))
}

/// Computes orthogonalized `SVAR` impulse response matrices $\Theta_h = \Phi_h P$ for horizons
/// `h = 0..=horizon`, where $P P^T = \hat{\Sigma}_u$ is the lower-triangular Cholesky factor.
pub fn svar_cholesky_irf(
    var: &VarEstimate,
    horizon: usize,
) -> Result<Vec<DMatrix<f64>>, TimeSeriesError> {
    let p_mat = cholesky_impact(&var.residual_cov)?;
    let k = var.k;
    let mut phi: Vec<DMatrix<f64>> = Vec::with_capacity(horizon + 1);
    phi.push(DMatrix::identity(k, k));
    for h in 1..=horizon {
        let mut next = DMatrix::zeros(k, k);
        for (l_idx, a_l) in var.lag_matrices.iter().enumerate() {
            let lag = l_idx + 1;
            if h >= lag {
                next += a_l * &phi[h - lag];
            }
        }
        phi.push(next);
    }
    Ok(phi.into_iter().map(|ph| ph * &p_mat).collect())
}

/// Computes Forecast-Error Variance Decomposition (`FEVD`) matrices for horizons `h = 0..=horizon`.
/// Entry `(i, j)` of matrix `h` is the share of `h`-step-ahead forecast error variance of
/// variable `i` attributable to structural shock `j` (each row sums to `1.0`).
pub fn fevd(var: &VarEstimate, horizon: usize) -> Result<Vec<DMatrix<f64>>, TimeSeriesError> {
    let irfs = svar_cholesky_irf(var, horizon)?;
    let k = var.k;
    let mut cum_sq: DMatrix<f64> = DMatrix::zeros(k, k);
    let mut out = Vec::with_capacity(horizon + 1);
    for theta in &irfs {
        for i in 0..k {
            for j in 0..k {
                cum_sq[(i, j)] += theta[(i, j)] * theta[(i, j)];
            }
        }
        let mut shares = DMatrix::zeros(k, k);
        for i in 0..k {
            let row_sum: f64 = (0..k).map(|j| cum_sq[(i, j)]).sum();
            if row_sum > 0.0 {
                for j in 0..k {
                    shares[(i, j)] = cum_sq[(i, j)] / row_sum;
                }
            }
        }
        out.push(shares);
    }
    Ok(out)
}
