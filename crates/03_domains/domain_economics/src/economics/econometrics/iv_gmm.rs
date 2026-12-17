//! Instrumental Variables (`2SLS`) and Two-Step Efficient Linear `GMM` with Hansen $J$-test.
// [cite:economics]

use super::ols::{CovarianceType, student_t_two_sided_p};
use crate::error::EconometricsError;
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use pure_math::pure_math::special_functions::gamma_beta::reg_incomplete_beta;

/// Result of Two-Stage Least Squares (`2SLS`) estimation.
#[derive(Debug, Clone)]
pub struct TwoSlsResult {
    /// Estimated structural coefficients $\hat{\beta}_{\mathrm{2SLS}}$ (`k x 1`).
    pub coefficients: DVector<f64>,
    /// Structural residuals $u = y - X\hat{\beta}_{\mathrm{2SLS}}$ (`n x 1`).
    pub residuals: DVector<f64>,
    /// Estimated covariance matrix (`k x k`).
    pub covariance: DMatrix<f64>,
    /// Standard errors (`k x 1`).
    pub std_errors: DVector<f64>,
    /// Individual $t$-statistics (`k x 1`).
    pub t_stats: DVector<f64>,
    /// Two-sided $p$-values (`k x 1`).
    pub p_values: DVector<f64>,
    /// Residual degrees of freedom $n - k$.
    pub df_resid: usize,
}

/// Result of Two-Step Efficient Linear Generalized Method of Moments (`GMM`).
#[derive(Debug, Clone)]
pub struct GmmResult {
    /// Two-step efficient GMM coefficients $\hat{\beta}_{\mathrm{GMM}}$ (`k x 1`).
    pub coefficients: DVector<f64>,
    /// Residuals $u = y - X\hat{\beta}_{\mathrm{GMM}}$ (`n x 1`).
    pub residuals: DVector<f64>,
    /// Asymptotic covariance matrix (`k x k`).
    pub covariance: DMatrix<f64>,
    /// Standard errors (`k x 1`).
    pub std_errors: DVector<f64>,
    /// Hansen $J$-statistic for overidentifying restrictions ($\chi^2(m - k)$).
    pub hansen_j: f64,
    /// Overidentification degrees of freedom $m - k$.
    pub j_df: usize,
    /// Upper-tail $p$-value of the Hansen $J$-test (`1.0` when exactly identified).
    pub j_p_value: f64,
}

fn chi2_upper_p(stat: f64, df: usize) -> f64 {
    if df == 0 || !stat.is_finite() || stat <= 0.0 {
        return 1.0;
    }
    // Approximate chi2(df) tail via F(df, 1e6) = reg_incomplete_beta
    let d1 = df as f64;
    let d2 = 1e6_f64;
    let f = stat / d1;
    reg_incomplete_beta(0.5 * d2, 0.5 * d1, d2 / (d2 + d1 * f)).clamp(0.0, 1.0)
}

fn compute_moment_cov(z: &DMatrix<f64>, u: &DVector<f64>) -> DMatrix<f64> {
    let (n, m) = z.shape();
    let mut s = DMatrix::zeros(m, m);
    for i in 0..n {
        let zi = z.row(i);
        let u2 = u[i] * u[i];
        for r in 0..m {
            for c in 0..m {
                s[(r, c)] += zi[r] * zi[c] * u2;
            }
        }
    }
    s / (n as f64)
}

fn compute_2sls_covariance(
    x_hat: &DMatrix<f64>,
    bread: &DMatrix<f64>,
    residuals: &DVector<f64>,
    cov_type: CovarianceType,
    df_resid: usize,
) -> DMatrix<f64> {
    let (n, k) = x_hat.shape();
    match cov_type {
        CovarianceType::Classical => {
            let s2 = residuals.dot(residuals) / (df_resid as f64);
            bread * s2
        }
        _ => {
            let mut meat = DMatrix::zeros(k, k);
            for i in 0..n {
                let xhi = x_hat.row(i);
                let e2 = residuals[i] * residuals[i];
                for r in 0..k {
                    for c in 0..k {
                        meat[(r, c)] += xhi[r] * xhi[c] * e2;
                    }
                }
            }
            let scale = if matches!(cov_type, CovarianceType::Hc1) {
                (n as f64) / (df_resid as f64)
            } else {
                1.0
            };
            &(bread * &(meat * scale)) * bread
        }
    }
}

/// Estimates linear instrumental variables regression $y = X\beta + u$ using instrument matrix $Z$
/// ($m \ge k$) via Two-Stage Least Squares (`2SLS`).
pub fn fit_2sls(
    x: &DMatrix<f64>,
    z: &DMatrix<f64>,
    y: &DVector<f64>,
    cov_type: CovarianceType,
) -> Result<TwoSlsResult, EconometricsError> {
    let (n, k) = x.shape();
    let (nz, m) = z.shape();
    if nz != n || y.len() != n {
        return Err(EconometricsError::DimensionMismatch {
            expected: n,
            actual: nz.min(y.len()),
        });
    }
    if m < k || n <= k {
        return Err(EconometricsError::InsufficientObservations {
            required: k.max(m) + 1,
            actual: n,
        });
    }
    let zt = z.transpose();
    let ztz_inv = (&zt * z)
        .try_inverse()
        .ok_or(EconometricsError::SingularMatrix {
            reason: "Z^T Z is singular",
        })?;
    let x_hat = z * &(&ztz_inv * &(&zt * x));
    let bread =
        (&x_hat.transpose() * &x_hat)
            .try_inverse()
            .ok_or(EconometricsError::SingularMatrix {
                reason: "X_hat^T X_hat is singular (weak or collinear instruments)",
            })?;
    let beta = &bread * &x_hat.tr_mul(y);
    let residuals = y - &(x * &beta);
    let df_resid = n - k;
    let covariance = compute_2sls_covariance(&x_hat, &bread, &residuals, cov_type, df_resid);

    let mut std_errors = DVector::zeros(k);
    let mut t_stats = DVector::zeros(k);
    let mut p_values = DVector::zeros(k);
    for j in 0..k {
        let se = covariance[(j, j)].max(0.0).sqrt();
        std_errors[j] = se;
        t_stats[j] = if se > 0.0 { beta[j] / se } else { 0.0 };
        p_values[j] = student_t_two_sided_p(t_stats[j], df_resid as f64);
    }

    Ok(TwoSlsResult {
        coefficients: beta,
        residuals,
        covariance,
        std_errors,
        t_stats,
        p_values,
        df_resid,
    })
}

/// Estimates two-step efficient linear `GMM` for moment conditions $\mathbb{E}[Z'(y - X\beta)] = 0$,
/// returning heteroskedasticity-robust standard errors and the Hansen $J$-statistic.
pub fn fit_gmm(
    x: &DMatrix<f64>,
    z: &DMatrix<f64>,
    y: &DVector<f64>,
) -> Result<GmmResult, EconometricsError> {
    let step1 = fit_2sls(x, z, y, CovarianceType::Hc0)?;
    let (n, k) = x.shape();
    let m = z.ncols();
    let s_hat = compute_moment_cov(z, &step1.residuals);
    let w_opt = s_hat
        .try_inverse()
        .ok_or(EconometricsError::SingularMatrix {
            reason: "GMM optimal weighting matrix S_hat is singular",
        })?;

    let ztx = (&z.transpose() * x) / (n as f64);
    let zty = z.tr_mul(y) / (n as f64);
    let ztx_t = ztx.transpose();
    let q_mat = &(&ztx_t * &w_opt) * &ztx;
    let q_inv = q_mat
        .try_inverse()
        .ok_or(EconometricsError::SingularMatrix {
            reason: "GMM second-step normal matrix is singular",
        })?;
    let beta = &q_inv * &(&(&ztx_t * &w_opt) * &zty);
    let residuals = y - &(x * &beta);
    let covariance = &q_inv / (n as f64);
    let mut std_errors = DVector::zeros(k);
    for j in 0..k {
        std_errors[j] = covariance[(j, j)].max(0.0).sqrt();
    }

    let g_bar = z.tr_mul(&residuals) / (n as f64);
    let hansen_j = ((n as f64) * g_bar.dot(&(&w_opt * &g_bar))).max(0.0);
    let j_df = m.saturating_sub(k);
    let j_p_value = chi2_upper_p(hansen_j, j_df);

    Ok(GmmResult {
        coefficients: beta,
        residuals,
        covariance,
        std_errors,
        hansen_j,
        j_df,
        j_p_value,
    })
}
