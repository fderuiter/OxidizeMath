//! Multi-competitor stagewise Plackett-Luce and pairwise Bradley-Terry ranking models.
// [cite:analytics]

/// Pairwise Bradley-Terry model, log-likelihood, Fisher information, and MM/Newton solvers.
pub mod bradley_terry;
/// Stagewise Plackett-Luce ranking probabilities, Fisher information, and MM/Newton solvers.
pub mod plackett_luce;
mod plackett_luce_fit;
#[cfg(test)]
mod tests;

pub use bradley_terry::{
    BradleyTerryModel, PairwiseComparison, bradley_terry_fisher_into, bradley_terry_log_likelihood,
    bradley_terry_probability, fit_bradley_terry_mm_into, fit_bradley_terry_newton_into,
};
pub use plackett_luce::{
    PlackettLuceModel, RankingFitConfig, RankingFitReport, equal_skill_plackett_luce_fisher_diag,
    fit_plackett_luce_mm_into, fit_plackett_luce_newton_into, plackett_luce_fisher_into,
    plackett_luce_log_likelihood, plackett_luce_order_probability, plackett_luce_workspace_bytes,
};

use pure_math::theory_verification;

theory_verification!(
    module = "analytics",
    constants = {
        EQUAL_SKILL_FOUR_WAY_FISHER = 23.0 / 48.0;
    },
    test = {
        use approx::assert_relative_eq;
        let prob = crate::analytics::rankings::plackett_luce_order_probability(
            &[4.0, 2.0, 1.2, 0.8],
            &[0, 1, 2, 3],
        )
        .expect("valid ranking");
        assert_relative_eq!(prob, 0.15, epsilon = 1e-12);
        let fisher = crate::analytics::rankings::equal_skill_plackett_luce_fisher_diag(4)
            .expect("valid 4-way Fisher");
        assert_relative_eq!(fisher, EQUAL_SKILL_FOUR_WAY_FISHER, epsilon = 1e-12);
    }
);
