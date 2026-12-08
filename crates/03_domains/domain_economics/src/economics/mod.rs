//! # Computational Economics
//!
//! Verified econometric inference, multivariate time series, linear rational-expectations
//! `DSGE` and heterogeneous-agent `HANK` macroeconomics, strategic game theory and Myerson
//! mechanism design, and social choice theory.
// [cite:economics]

/// Econometrics: OLS (HC0–HC3, Newey-West HAC), 2SLS, two-step GMM, TWFE DiD, and ZIP count inference.
pub mod econometrics;
/// Strategic game theory, evolutionary dynamics, mean-field games, Myerson optimal auctions, and VCG.
pub mod game_theory;
/// Macroeconomics: Blanchard-Kahn DSGE over Tier 2 `QZ`, Aiyagari/HANK equilibrium, and Kalman filtering.
pub mod macroeconomics;
/// Social choice: Condorcet, Schulze, Borda, IRV, Gale-Shapley stable matching, and Shapley values.
pub mod social_choice;
/// Time series: VAR(p), Cholesky SVAR impulse responses, FEVD, ARCH, and GARCH(1, 1).
pub mod time_series;

/// Error types for `domain_economics`.
pub use crate::error;

use pure_math::theory_verification;

theory_verification!(
    module = "economics",
    constants = {
        UNIFORM_MYERSON_RESERVE = 0.5;
    },
    test = {
        use crate::economics::game_theory::mechanism_design::distribution::Uniform;
        use crate::economics::game_theory::mechanism_design::optimal_reserve_price;
        let dist = Uniform::new(0.0, 1.0).unwrap();
        let r_star = optimal_reserve_price(&dist, 0.0, 1.0);
        assert!((r_star - UNIFORM_MYERSON_RESERVE).abs() < 1e-6);
    }
);
