//! Multivariate time series (`VAR(p)`, Cholesky `SVAR` impulse responses, `FEVD`)
//! and conditional heteroskedasticity volatility models (`ARCH`, `GARCH(1, 1)`).
// [cite:economics]

/// Conditional volatility models (`ARCH(q)` and `GARCH(1, 1)`) via Gaussian QML.
pub mod garch;
/// Vector Autoregression (`VAR(p)`), Cholesky `SVAR` impulse responses, and `FEVD`.
pub mod var;

pub use garch::{
    ArchEstimate, Garch11Estimate, filter_garch11_variance, fit_arch, fit_garch11,
    garch11_log_likelihood,
};
pub use var::{VarEstimate, fevd, fit_var, svar_cholesky_irf};
