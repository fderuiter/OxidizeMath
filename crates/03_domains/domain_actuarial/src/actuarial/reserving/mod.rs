// [cite:actuarial_mathematics]
//! Property-casualty loss reserving (`Mack Chain-Ladder`, `Bornhuetter-Ferguson`) and credibility.

/// Bornhuetter-Ferguson reserving blending a-priori expected losses with development factors.
#[cfg(feature = "alloc")]
pub mod bornhuetter_ferguson;
/// Mack (1993) distribution-free Chain-Ladder `IBNR` and standard error estimator.
#[cfg(feature = "alloc")]
pub mod chain_ladder;
/// Bühlmann and Bühlmann-Straub empirical Bayes credibility rating estimators.
pub mod credibility;

#[cfg(feature = "alloc")]
pub use bornhuetter_ferguson::{BornhuetterFergusonResult, bornhuetter_ferguson};
#[cfg(feature = "alloc")]
pub use chain_ladder::{
    LossTriangle, MackChainLadderResult, mack_chain_ladder, mack_chain_ladder_into,
};
#[cfg(feature = "alloc")]
pub use credibility::{BuhlmannStraubResult, buhlmann_straub_credibility};
pub use credibility::{CredibilityClass, buhlmann_rate};
