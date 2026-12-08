//! Econometric inference: `OLS` (`HC0`–`HC3`, Newey-West `HAC`), `2SLS`, two-step `GMM`,
//! two-way fixed-effects `DiD`, and Zero-Inflated Poisson (`ZIP`) count inference.
// [cite:economics]

/// Covariate Zero-Inflated Poisson (`ZIP`) count inference with Fisher-information standard errors.
pub mod count;
/// Two-way fixed-effects Difference-in-Differences (`DiD`) estimator.
pub mod did;
/// Instrumental-variables `2SLS` and two-step efficient linear `GMM` with Hansen $J$-test.
pub mod iv_gmm;
/// Ordinary Least Squares (`OLS`) with `HC0`–`HC3` and Newey-West `HAC` covariance estimators.
pub mod ols;

pub use count::{ZipInferenceResult, fit_zip_count_em, fit_zip_count_mle};
pub use did::{DidResult, fit_twfe_did};
pub use iv_gmm::{GmmResult, TwoSlsResult, fit_2sls, fit_gmm};
pub use ols::{CovarianceType, OlsResult, fit_ols, fit_ols_with_workspace};
