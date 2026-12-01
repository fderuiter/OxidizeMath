// [cite:pure_logic_order]
#![no_std]
#![doc = include_str!("../README.md")]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "std")]
extern crate std;

/// Conjunctive Normal Form (CNF), Tseitin transformation, and pigeonhole encodings.
pub mod cnf;
/// Stack-allocated `#![no_std]` error types for discrete logic and order theory.
pub mod error;
/// First-order logic AST arenas and Martelli-Montanari syntactic unification.
pub mod fol;
/// Triangular-norm fuzzy sets and Pawlak rough set approximations.
pub mod fuzzy_rough;
/// Monotone Galois connections, closure operators, and Knaster-Tarski fixed-point solvers.
pub mod galois;
/// Bounded, distributive, and complete lattice traits and finite lattice builders.
pub mod lattice;
/// Finite partially ordered sets (`Poset`), Hasse cover relations, chains, and antichains.
pub mod poset;
/// Propositional AST arena, non-recursive evaluator, and finite-domain quantifiers.
pub mod prop_ast;
/// Iterative 2-watched-literal 1-UIP Conflict-Driven Clause Learning (CDCL) SAT solver.
pub mod sat_cdcl;
/// Iterative 2-watched-literal Davis-Putnam-Logemann-Loveland (DPLL) SAT solver.
pub mod sat_dpll;
/// Arena-indexed SKI combinator calculus ($S, K, I$) and bounded normal-order reduction.
pub mod ski;

pub use cnf::{CnfBuilder, CnfView, Lit, encode_pigeonhole, tseitin_to_cnf};
pub use error::{LogicOrderError, LogicResult};
pub use fol::{
    FolFormulaArena, FolId, FolNode, TermArena, TermId, TermNode, UnifyConfig, unify_terms,
};
pub use fuzzy_rough::{
    FuzzySet, RoughStats, TNorm, fuzzy_compose_max_tnorm, pawlak_rough_approximations,
};
pub use galois::{
    GaloisConnection, solve_tarski_gfp, solve_tarski_lfp, verify_closure_operator,
    verify_monotone_map,
};
pub use lattice::{
    BoundedLattice, CompleteLattice, DistributiveLattice, FiniteLattice, Lattice, PowersetLattice,
};
pub use poset::Poset;
pub use prop_ast::{
    PropArena, PropId, PropNode, eval_prop, exists_slice, forall_slice, negate_exists_slice,
    negate_forall_slice, verify_bounded_induction,
};
pub use sat_cdcl::{CdclConfig, CdclScratch, CdclStats, solve_cdcl};
pub use sat_dpll::{DpllConfig, DpllScratch, SatOutcome, solve_dpll};
pub use ski::{SkiArena, SkiId, SkiNode, SkiStepFrame, reduce_ski};

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
mod tests_logic;
#[cfg(test)]
mod tests_order;

#[inline]
pub(crate) const fn mat_idx(row: usize, col: usize, ncols: usize) -> usize {
    row * ncols + col
}
