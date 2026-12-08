//! Social choice theory: Condorcet pairwise matrices, Schulze beatpaths, Borda counts,
//! instant-runoff voting (`IRV`), Gale-Shapley stable matching, and Shapley values.
// [cite:economics]

/// Cooperative game theory: exact Shapley value calculators.
pub mod cooperative;
/// Two-sided market design: Gale-Shapley deferred-acceptance stable matching.
pub mod matching;
/// Ranked-choice voting rules: Condorcet, Schulze, Borda, and Instant-Runoff Voting (`IRV`).
pub mod voting;

pub use cooperative::shapley_values;
pub use matching::{StableMatching, gale_shapley, is_stable_matching};
pub use voting::{
    BordaResult, IrvResult, SchulzeResult, borda_count, condorcet_matrix, condorcet_winner,
    instant_runoff, schulze_method,
};
