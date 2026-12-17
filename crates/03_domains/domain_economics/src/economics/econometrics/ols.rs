//! Ordinary Least Squares (`OLS`) over Tier 2 `engine_linalg` QR/SVD kernels with
//! Classical, White `HC0`–`HC3`, and Newey-West `HAC` covariance estimators, plus $t$ and $F$ tests.
// [cite:economics]

use crate::error::EconometricsError;
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use engine_linalg::{
    OwnedByteArena, SolverWorkspace, mat_idx, qr_or_svd_solve, qr_or_svd_workspace_len,
};
use pure_math::pure_math::special_functions::gamma_beta::reg_incomplete_beta;

/// Covariance estimator specification for [`fit_ols`] and [`fit_ols_with_workspace`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CovarianceType {
    /// Classical homoskedastic OLS covariance $s^2 (X^T X)^{-1}$.
    Classical,
    /// White (1980) heteroskedasticity-consistent `HC0`.
    Hc0,
    /// Degrees-of-freedom adjusted `HC1`: $\frac{n}{n-k}\text{HC0}$.
    Hc1,
    /// Leverage-adjusted `HC2`: $e_i^2 / (1 - h_{ii})$.
    Hc2,
    /// MacKinnon-White (1985) jackknife-like `HC3`: $e_i^2 / (1 - h_{ii})^2$.
    Hc3,
    /// Newey-West (1987) Bartlett-kernel heteroskedasticity and autocorrelation consistent (`HAC`).
    NeweyWest {
        /// Maximum truncation lag $L \ge 0$.
        max_lag: usize,
    },
}

/// Fitted Ordinary Least Squares result with inference statistics.
#[derive(Debug, Clone)]
pub struct OlsResult {
    /// Estimated regression coefficients $\hat{\beta}$ (`k x 1`).
    pub coefficients: DVector<f64>,
    /// Residual vector $e = y - X\hat{\beta}$ (`n x 1`).
    pub residuals: DVector<f64>,
    /// Estimated covariance matrix $\widehat{\mathrm{Cov}}(\hat{\beta})$ (`k x k`).
    pub covariance: DMatrix<f64>,
    /// Standard errors $\sqrt{\mathrm{diag}(\widehat{\mathrm{Cov}}(\hat{\beta}))}$.
    pub std_errors: DVector<f64>,
    /// Individual $t$-statistics $t_j = \hat{\beta}_j / \mathrm{SE}(\hat{\beta}_j)$.
    pub t_stats: DVector<f64>,
    /// Two-sided $p$-values from Student-$t(n - k)$ distribution.
    pub p_values: DVector<f64>,
    /// Coefficient of determination $R^2$.
    pub r_squared: f64,
    /// Adjusted $R^2$.
    pub adj_r_squared: f64,
    /// Overall $F$-statistic (joint test of all non-intercept slopes if $k > 1$, else all coefficients).
    pub f_stat: f64,
    /// Upper-tail $p$-value of the overall $F$-test.
    pub f_p_value: f64,
    /// Residual degrees of freedom $n - k$.
    pub df_resid: usize,
}

/// Two-sided Student-$t$ $p$-value for statistic `t` and degrees of freedom `df`.
#[must_use]
pub fn student_t_two_sided_p(t: f64, df: f64) -> f64 {
    if !t.is_finite() || df <= 0.0 {
        return f64::NAN;
    }
    let x = df / (df + t * t);
    reg_incomplete_beta(0.5 * df, 0.5, x).clamp(0.0, 1.0)
}

/// Upper-tail $F(d_1, d_2)$ $p$-value.
#[must_use]
pub fn f_upper_tail_p(f_stat: f64, d1: f64, d2: f64) -> f64 {
    if !f_stat.is_finite() || f_stat <= 0.0 || d1 <= 0.0 || d2 <= 0.0 {
        return 1.0;
    }
    let x = d2 / (d2 + d1 * f_stat);
    reg_incomplete_beta(0.5 * d2, 0.5 * d1, x).clamp(0.0, 1.0)
}

fn invert_xtx(x: &DMatrix<f64>) -> Result<DMatrix<f64>, EconometricsError> {
    let xtx = &x.transpose() * x;
    xtx.try_inverse().ok_or(EconometricsError::SingularMatrix {
        reason: "X^T X is singular or ill-conditioned",
    })
}

fn compute_sandwich_meat(
    x: &DMatrix<f64>,
    e: &DVector<f64>,
    xtx_inv: &DMatrix<f64>,
    cov_type: CovarianceType,
) -> DMatrix<f64> {
    let (n, k) = x.shape();
    let mut meat = DMatrix::zeros(k, k);
    match cov_type {
        CovarianceType::Classical => meat,
        CovarianceType::Hc0 | CovarianceType::Hc1 | CovarianceType::Hc2 | CovarianceType::Hc3 => {
            let scale = if matches!(cov_type, CovarianceType::Hc1) {
                (n as f64) / ((n - k) as f64)
            } else {
                1.0
            };
            for i in 0..n {
                let xi = x.row(i);
                let hii = if matches!(cov_type, CovarianceType::Hc2 | CovarianceType::Hc3) {
                    let mut quad = 0.0;
                    for r in 0..k {
                        for c in 0..k {
                            quad += xi[r] * xtx_inv[(r, c)] * xi[c];
                        }
                    }
                    quad.clamp(0.0, 1.0 - 1e-10)
                } else {
                    0.0
                };
                let denom = match cov_type {
                    CovarianceType::Hc2 => 1.0 - hii,
                    CovarianceType::Hc3 => (1.0 - hii) * (1.0 - hii),
                    _ => 1.0,
                };
                let w = scale * (e[i] * e[i]) / denom;
                for r in 0..k {
                    for c in 0..k {
                        meat[(r, c)] += xi[r] * xi[c] * w;
                    }
                }
            }
            meat
        }
        CovarianceType::NeweyWest { max_lag } => {
            let l_max = max_lag.min(n.saturating_sub(1));
            for i in 0..n {
                let xi = x.row(i);
                let e2 = e[i] * e[i];
                for r in 0..k {
                    for c in 0..k {
                        meat[(r, c)] += xi[r] * xi[c] * e2;
                    }
                }
            }
            for lag in 1..=l_max {
                let weight = 1.0 - (lag as f64) / ((l_max + 1) as f64);
                let mut gamma_l = DMatrix::<f64>::zeros(k, k);
                for t in lag..n {
                    let xt = x.row(t);
                    let xtm = x.row(t - lag);
                    let prod = e[t] * e[t - lag];
                    for r in 0..k {
                        for c in 0..k {
                            gamma_l[(r, c)] += xt[r] * xtm[c] * prod;
                        }
                    }
                }
                for r in 0..k {
                    for c in 0..k {
                        meat[(r, c)] += (gamma_l[(r, c)] + gamma_l[(c, r)]) * weight;
                    }
                }
            }
            meat
        }
    }
}

fn solve_ols_beta_with_workspace(
    x: &DMatrix<f64>,
    y: &DVector<f64>,
    workspace: &mut (impl SolverWorkspace + ?Sized),
) -> Result<DVector<f64>, EconometricsError> {
    let (n, k) = x.shape();
    let mut cur = workspace.cursor();
    let a_row = cur.alloc_slice::<f64>(n * k)?;
    for r in 0..n {
        for c in 0..k {
            a_row[mat_idx(r, c, k)] = x[(r, c)];
        }
    }
    let beta_buf = cur.alloc_slice::<f64>(k)?;
    let col_perm = cur.alloc_slice::<usize>(k)?;
    let mut sub = cur.into_arena();
    qr_or_svd_solve(a_row, n, k, y.as_slice(), beta_buf, col_perm, &mut sub)?;
    Ok(DVector::from_column_slice(beta_buf))
}

fn compute_ols_f_test(
    x: &DMatrix<f64>,
    beta: &DVector<f64>,
    covariance: &DMatrix<f64>,
    df_resid: usize,
) -> (f64, f64) {
    let (n, k) = x.shape();
    let has_intercept = k > 1 && (0..n).all(|i| (x[(i, 0)] - 1.0).abs() < 1e-12);
    let (start_idx, df1) = if has_intercept { (1, k - 1) } else { (0, k) };
    let sub_b = beta.rows(start_idx, df1);
    let sub_v = DMatrix::from_fn(df1, df1, |r, c| covariance[(start_idx + r, start_idx + c)]);
    let f_stat = if let Some(inv_v) = sub_v.try_inverse() {
        let wald = sub_b.dot(&(&inv_v * &sub_b));
        (wald / (df1 as f64)).max(0.0)
    } else {
        0.0
    };
    (f_stat, f_upper_tail_p(f_stat, df1 as f64, df_resid as f64))
}

/// Estimates `OLS` using caller-supplied `workspace` for the QR/SVD least-squares solve.
pub fn fit_ols_with_workspace(
    x: &DMatrix<f64>,
    y: &DVector<f64>,
    cov_type: CovarianceType,
    workspace: &mut (impl SolverWorkspace + ?Sized),
) -> Result<OlsResult, EconometricsError> {
    let (n, k) = x.shape();
    if y.len() != n {
        return Err(EconometricsError::DimensionMismatch {
            expected: n,
            actual: y.len(),
        });
    }
    if k == 0 || n <= k {
        return Err(EconometricsError::InsufficientObservations {
            required: k + 1,
            actual: n,
        });
    }
    if x.iter().any(|v| !v.is_finite()) || y.iter().any(|v| !v.is_finite()) {
        return Err(EconometricsError::InvalidParameter {
            name: "x_or_y",
            value: f64::NAN,
        });
    }
    let beta = solve_ols_beta_with_workspace(x, y, workspace)?;
    let residuals = y - &(x * &beta);
    let rss = residuals.dot(&residuals);
    let df_resid = n - k;
    let xtx_inv = invert_xtx(x)?;
    let covariance = match cov_type {
        CovarianceType::Classical => &xtx_inv * (rss / (df_resid as f64)),
        _ => &(&xtx_inv * &compute_sandwich_meat(x, &residuals, &xtx_inv, cov_type)) * &xtx_inv,
    };

    let mut std_errors = DVector::zeros(k);
    let mut t_stats = DVector::zeros(k);
    let mut p_values = DVector::zeros(k);
    for j in 0..k {
        let se = covariance[(j, j)].max(0.0).sqrt();
        std_errors[j] = se;
        t_stats[j] = if se > 0.0 { beta[j] / se } else { 0.0 };
        p_values[j] = student_t_two_sided_p(t_stats[j], df_resid as f64);
    }
    let y_mean = y.mean();
    let tss: f64 = y.iter().map(|&yi| (yi - y_mean) * (yi - y_mean)).sum();
    let r_squared = if tss > 0.0 { 1.0 - rss / tss } else { 1.0 };
    let adj_r_squared = if n > k && tss > 0.0 {
        1.0 - (1.0 - r_squared) * ((n - 1) as f64) / (df_resid as f64)
    } else {
        r_squared
    };
    let (f_stat, f_p_value) = compute_ols_f_test(x, &beta, &covariance, df_resid);

    Ok(OlsResult {
        coefficients: beta,
        residuals,
        covariance,
        std_errors,
        t_stats,
        p_values,
        r_squared,
        adj_r_squared,
        f_stat,
        f_p_value,
        df_resid,
    })
}

/// Convenience wrapper for [`fit_ols_with_workspace`] allocating a temporary `OwnedByteArena`.
pub fn fit_ols(
    x: &DMatrix<f64>,
    y: &DVector<f64>,
    cov_type: CovarianceType,
) -> Result<OlsResult, EconometricsError> {
    let (n, k) = x.shape();
    let elems = n * k + k + qr_or_svd_workspace_len(n, k) + 64;
    let bytes = elems * core::mem::size_of::<f64>() + k * core::mem::size_of::<usize>() + 1024;
    let mut ws = OwnedByteArena::with_capacity(bytes);
    fit_ols_with_workspace(x, y, cov_type, &mut ws)
}
