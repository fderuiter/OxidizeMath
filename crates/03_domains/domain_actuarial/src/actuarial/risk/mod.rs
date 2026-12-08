// [cite:actuarial_mathematics]
//! Collective risk modeling: Panjer $(a, b, 0)$ recursion, Pollaczek-Khinchine ruin, and reinsurance.

/// Panjer $(a, b, 0)$ recursion for compound Poisson and Negative Binomial aggregate claims.
pub mod panjer;
/// Excess-of-loss (`XL`) and aggregate stop-loss reinsurance layer pricing.
pub mod reinsurance;
/// Pollaczek-Khinchine compound geometric solvers for light- and heavy-tailed ultimate ruin.
pub mod ruin;

#[cfg(feature = "alloc")]
pub use panjer::panjer_recursion;
pub use panjer::{FrequencyLaw, PanjerSummary, panjer_recursion_into, panjer_summary};
pub use reinsurance::{ReinsuranceLayerResult, stop_loss_net_premium, xl_layer_expected_loss};
#[cfg(feature = "alloc")]
pub use ruin::pollaczek_khinchine_pareto_ruin;
pub use ruin::{ParetoSeverity, RuinResult, exponential_ruin_exact, pollaczek_khinchine_ruin_into};
