//! Demography: Leslie & Lefkovitch matrices, Euler-Lotka renewal equations, and SVD Lee-Carter mortality.
// [cite:analytics]

/// Euler-Lotka net reproductive rate $R_0$, intrinsic growth rate $r$, and generation time.
pub mod euler_lotka;
/// SVD-based Lee-Carter mortality decomposition, drift forecasting, and cohort survival projections.
pub mod lee_carter;
/// Age-structured Leslie and stage-structured Lefkovitch population projection matrices.
pub mod leslie;
#[cfg(test)]
mod tests;

pub use euler_lotka::{
    EulerLotkaSummary, euler_lotka_intrinsic_rate, euler_lotka_summary, mean_generation_time,
    net_reproductive_rate,
};
pub use lee_carter::{
    LeeCarterModel, cohort_survival_from_rates, lee_carter_fit_into, lee_carter_workspace_bytes,
};
pub use leslie::{LefkovitchMatrix, LeslieMatrix, PopulationGrowthSummary, leslie_workspace_bytes};

use pure_math::theory_verification;

theory_verification!(
    module = "analytics",
    constants = {
        STATIONARY_R0 = 1.0;
        STATIONARY_INTRINSIC_R = 0.0;
    },
    test = {
        use approx::assert_relative_eq;
        let ages = [1.0, 2.0, 3.0];
        let lx = [0.8, 0.5, 0.2];
        let mx = [0.5, 0.8, 1.0];
        let r0 = crate::analytics::demography::net_reproductive_rate(&lx, &mx).expect("R0");
        assert_relative_eq!(r0, STATIONARY_R0, epsilon = 1e-12);
        let r = crate::analytics::demography::euler_lotka_intrinsic_rate(&ages, &lx, &mx)
            .expect("intrinsic rate");
        assert_relative_eq!(r, STATIONARY_INTRINSIC_R, epsilon = 1e-12);
    }
);
