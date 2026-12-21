// [cite:actuarial_mathematics]
//! Actuarial science domain modules: life contingencies, collective risk, loss reserving, and EVT.

/// Actuarial science domain errors.
pub use crate::error;
/// Extreme value theory (`GEV`, `GPD` `POT`) and tail-dependent copulas (`Clayton`, `Gumbel`, `Student-t`).
pub mod evt;
/// Headless CSV/JSON loss-triangle parser and actuarial audit report formatters.
#[cfg(feature = "std")]
pub mod io;
/// Mortality laws (`Gompertz-Makeham`, `Lee-Carter`), life tables, Thiele reserves, and Greenwood SE.
pub mod mortality;
/// Property-casualty loss reserving (`Mack Chain-Ladder`, `Bornhuetter-Ferguson`) and `Bühlmann-Straub` credibility.
pub mod reserving;
/// Collective risk (`Panjer` recursion), `Pollaczek-Khinchine` heavy-tailed ruin, and reinsurance pricing.
pub mod risk;
