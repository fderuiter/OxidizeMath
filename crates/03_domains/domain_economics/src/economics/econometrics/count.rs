//! Zero-Inflated Poisson (`ZIP`) count inference wrapper exposing Fisher-information
//! standard errors and Wald $z$-statistics over `pure_math::statistics::zip_regression`.
// [cite:economics]

use crate::error::EconometricsError;
use engine_linalg::nalgebra::{DMatrix, DVector};
use engine_linalg::nalgebra_interop::FromNalgebra;
use pure_math::pure_math::statistics::zip_regression::{Count, ZipFitResult, ZipRegression};

/// Covariate `ZIP` regression inference result with Fisher-information standard errors.
#[derive(Debug, Clone)]
pub struct ZipInferenceResult {
    /// Underlying `pure_math` fitted parameters, log-likelihood, and covariance matrix.
    pub fit: ZipFitResult,
    /// Asymptotic standard errors for count coefficients $\hat{\beta}$.
    pub beta_std_errors: DVector<f64>,
    /// Asymptotic standard errors for zero-inflation coefficients $\hat{\alpha}$.
    pub alpha_std_errors: DVector<f64>,
    /// Wald $z$-statistics for $\hat{\beta}$.
    pub beta_z_stats: DVector<f64>,
    /// Wald $z$-statistics for $\hat{\alpha}$.
    pub alpha_z_stats: DVector<f64>,
    /// Akaike Information Criterion $\mathrm{AIC} = 2(p + q) - 2\ell$.
    pub aic: f64,
    /// Bayesian Information Criterion $\mathrm{BIC} = (p + q)\ln n - 2\ell$.
    pub bic: f64,
}

fn build_inference(fit: ZipFitResult, n_obs: usize) -> ZipInferenceResult {
    let p = fit.beta.len();
    let q = fit.alpha.len();
    let mut beta_se = DVector::zeros(p);
    let mut beta_z = DVector::zeros(p);
    for j in 0..p {
        let se = fit.covariance[(j, j)].max(0.0).sqrt();
        beta_se[j] = se;
        beta_z[j] = if se > 0.0 { fit.beta[j] / se } else { 0.0 };
    }
    let mut alpha_se = DVector::zeros(q);
    let mut alpha_z = DVector::zeros(q);
    for j in 0..q {
        let se = fit.covariance[(p + j, p + j)].max(0.0).sqrt();
        alpha_se[j] = se;
        alpha_z[j] = if se > 0.0 { fit.alpha[j] / se } else { 0.0 };
    }
    let k_total = (p + q) as f64;
    let aic = 2.0 * k_total - 2.0 * fit.log_likelihood;
    let bic = k_total * (n_obs as f64).ln() - 2.0 * fit.log_likelihood;
    ZipInferenceResult {
        fit,
        beta_std_errors: beta_se,
        alpha_std_errors: alpha_se,
        beta_z_stats: beta_z,
        alpha_z_stats: alpha_z,
        aic,
        bic,
    }
}

/// Fits a covariate `ZIP` regression via EM (`ZipRegression::fit_em`) and returns Wald inference.
pub fn fit_zip_count_em(
    counts: Vec<Count>,
    x: DMatrix<f64>,
    z: DMatrix<f64>,
    max_iter: usize,
    tol: f64,
) -> Result<ZipInferenceResult, EconometricsError> {
    let n = counts.len();
    let model = ZipRegression::new(
        counts,
        engine_linalg::DenseMatrix::from_nalgebra(x),
        engine_linalg::DenseMatrix::from_nalgebra(z),
    )?;
    let fit = model.fit_em(max_iter, tol)?;
    Ok(build_inference(fit, n))
}

/// Fits a covariate `ZIP` regression via Fisher-scoring MLE (`ZipRegression::fit_mle`) and returns Wald inference.
pub fn fit_zip_count_mle(
    counts: Vec<Count>,
    x: DMatrix<f64>,
    z: DMatrix<f64>,
    max_iter: usize,
    tol: f64,
) -> Result<ZipInferenceResult, EconometricsError> {
    let n = counts.len();
    let model = ZipRegression::new(
        counts,
        engine_linalg::DenseMatrix::from_nalgebra(x),
        engine_linalg::DenseMatrix::from_nalgebra(z),
    )?;
    let fit = model.fit_mle(max_iter, tol)?;
    Ok(build_inference(fit, n))
}
