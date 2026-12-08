//! Psychometrics: 1PL/2PL/3PL IRT, Samejima GRM, EAP/MAP scoring, Fisher CAT, and reliability.
// [cite:analytics]

/// Computerized Adaptive Testing (CAT) maximum-Fisher-information item selection and session loop.
pub mod cat;
/// Dichotomous 1PL/2PL/3PL Item Response Theory and Samejima Graded Response Model curves.
pub mod irt;
/// Classical and factor-analytic reliability indices (Cronbach's $\alpha$ and McDonald's $\omega$).
pub mod reliability;
/// Expected A Posteriori (`EAP`) quadrature and Maximum A Posteriori (`MAP`) ability estimators.
pub mod scoring;
#[cfg(test)]
mod tests;

pub use cat::{
    CatConfig, CatReport, cat_workspace_bytes, run_cat_session_into, select_next_item_max_fisher,
};
pub use irt::{GradedResponseItem, IrtItem};
pub use reliability::{cronbach_alpha, mcdonald_omega};
pub use scoring::{
    AbilityEstimate, EapConfig, MapConfig, eap_workspace_bytes, score_eap_into, score_map,
};

use pure_math::theory_verification;

theory_verification!(
    module = "analytics",
    constants = {
        RASCH_AT_DIFFICULTY = 0.5;
        MAX_1PL_FISHER = 0.25;
    },
    test = {
        use approx::assert_relative_eq;
        let item = crate::analytics::psychometrics::IrtItem::one_pl(0.5).expect("1PL item");
        assert_relative_eq!(item.probability(0.5), RASCH_AT_DIFFICULTY, epsilon = 1e-12);
        assert_relative_eq!(
            item.fisher_information(0.5),
            MAX_1PL_FISHER,
            epsilon = 1e-12
        );
    }
);
