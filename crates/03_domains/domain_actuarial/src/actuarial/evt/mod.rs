// [cite:actuarial_mathematics]
//! Extreme Value Theory (`GEV`, `GPD` `POT`) and tail-dependent copulas (`Clayton`, `Gumbel`, `Student-t`).

/// Lower- and upper-tail-dependent copulas (`Clayton`, `Gumbel`, `Student-t`) and Gaussian baseline.
pub mod copulas;
mod copulas_special;
/// Generalized Extreme Value (`GEV`) block-maxima distribution and PWM estimator.
pub mod gev;
/// Generalized Pareto (`GPD`) Peaks-Over-Threshold (`POT`) `VaR`/`SCR` and `TVaR`/`PML` estimators.
pub mod gpd;

pub use copulas::{
    ClaytonCopula, CopulaTailComparison, GumbelCopula, StudentTCopula, compare_tail_crash_copulas,
    equicorr_gaussian_joint_tail,
};
#[cfg(feature = "alloc")]
pub use gev::fit_gev_pwm;
pub use gev::{GevDistribution, fit_gev_pwm_into};
pub use gpd::{GpdDistribution, PotRiskEstimate};
#[cfg(feature = "alloc")]
pub use gpd::{fit_gpd_pwm, pot_var_tvar};
