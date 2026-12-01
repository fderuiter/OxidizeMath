// [cite:pure_logic_order]
//! Stack-allocated `#![no_std]` error types for `pure_logic_order`.

use core::fmt;
use math_diagnostics::{Diagnostic, DiagnosticVisitor, Severity};

/// Result alias for discrete logic, unification, and order-theoretic kernels.
pub type LogicResult<T> = Result<T, LogicOrderError>;

/// Typed failure modes across propositional/FOL arenas, SAT solvers, unification, SKI, and order theory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LogicOrderError {
    /// Caller-provided AST or clause arena exhausted its slice capacity.
    ArenaCapacityExceeded {
        /// Capacity of the full caller slice.
        capacity: usize,
    },
    /// Caller-provided scratch slice was smaller than required by the solver.
    ScratchCapacityExceeded {
        /// Minimum required elements.
        required: usize,
        /// Provided slice length.
        available: usize,
    },
    /// Referenced AST node index lies outside the populated arena or violates DAG topological order.
    InvalidNodeId {
        /// Invalid node identifier.
        id: u32,
        /// Populated node count.
        count: usize,
    },
    /// Propositional or first-order variable index exceeds the declared variable domain.
    InvalidVariable {
        /// Variable identifier.
        var: u32,
        /// Declared variable count.
        max_vars: usize,
    },
    /// Literal encoded variable `0` (signed DIMACS literals must be non-zero) or invalid offset table.
    InvalidClauseLiteral,
    /// SAT solver reached the caller's conflict budget before proving `SAT` or `UNSAT`.
    ConflictBudgetExceeded {
        /// Configured conflict cap.
        budget: usize,
    },
    /// Bounded rewriting, SKI reduction, or fixed-point iteration exceeded `max_steps`.
    StepLimitExceeded {
        /// Configured maximum step count.
        max_steps: usize,
    },
    /// Martelli-Montanari occurs-check detected a cyclic self-reference `var in vars(term)`.
    OccursCheckFailed {
        /// Variable being bound.
        var: u32,
        /// Cyclic term identifier.
        term: u32,
    },
    /// Term nesting depth exceeded the configured bound during unification or evaluation.
    DepthLimitExceeded {
        /// Configured maximum depth.
        max_depth: usize,
    },
    /// Function symbol or arity mismatch during syntactic unification.
    SymbolClash {
        /// Left function symbol id.
        lhs_sym: u32,
        /// Left function arity.
        lhs_arity: u16,
        /// Right function symbol id.
        rhs_sym: u32,
        /// Right function arity.
        rhs_arity: u16,
    },
    /// Distinct ground constants failed to unify.
    ConstantClash {
        /// Left constant id.
        lhs: u32,
        /// Right constant id.
        rhs: u32,
    },
    /// Attempted to unify a constant with a compound function application.
    ConstantFuncClash,
    /// Input or output slice dimensions do not match expected problem dimensions.
    DimensionMismatch {
        /// Expected slice length.
        expected: usize,
        /// Provided slice length.
        actual: usize,
    },
    /// Binary relation violated reflexivity (`!(x <= x)`).
    NotReflexive {
        /// Witness element missing self-relation.
        elem: usize,
    },
    /// Binary relation violated antisymmetry (`a <= b` and `b <= a` for `a != b`).
    NotAntisymmetric {
        /// First distinct element.
        a: usize,
        /// Second distinct element.
        b: usize,
    },
    /// Binary relation violated transitivity (`a <= b` and `b <= c` without `a <= c`).
    NotTransitive {
        /// First element in chain.
        a: usize,
        /// Middle element in chain.
        b: usize,
        /// Last element in chain.
        c: usize,
    },
    /// Pair of poset elements lacks a unique least upper bound (join) or greatest lower bound (meet).
    NotALattice {
        /// First poset element.
        a: usize,
        /// Second poset element.
        b: usize,
    },
    /// Finite lattice violated the distributive identity `a /\ (b \/ c) == (a /\ b) \/ (a /\ c)`.
    NotDistributive {
        /// Witness `a`.
        a: usize,
        /// Witness `b`.
        b: usize,
        /// Witness `c`.
        c: usize,
    },
    /// Supplied operator or map violated order monotonicity (`x <= y` did not imply `f(x) <= f(y)`).
    NotMonotone,
    /// Adjoint pair violated `alpha(x) <=_Q y <=> x <=_P gamma(y)`.
    GaloisLawViolated {
        /// Element in lower poset `P`.
        x: usize,
        /// Element in upper poset `Q`.
        y: usize,
    },
    /// Map violated closure operator extensivity, monotonicity, or idempotence.
    NotAClosureOperator {
        /// Witness element.
        elem: usize,
    },
    /// Fuzzy membership value lay outside `[0.0, 1.0]` or was non-finite.
    InvalidMembership {
        /// Element index with invalid membership grade.
        index: usize,
    },
}

impl LogicOrderError {
    fn write_structural(&self, f: &mut fmt::Formatter<'_>) -> Option<fmt::Result> {
        match *self {
            Self::ArenaCapacityExceeded { capacity } => {
                Some(write!(f, "arena slice capacity ({capacity}) exceeded"))
            }
            Self::ScratchCapacityExceeded {
                required,
                available,
            } => Some(write!(
                f,
                "scratch buffer too small: need {required}, got {available}"
            )),
            Self::InvalidNodeId { id, count } => Some(write!(
                f,
                "invalid AST node id {id} for arena of length {count}"
            )),
            Self::InvalidVariable { var, max_vars } => Some(write!(
                f,
                "variable {var} exceeds variable count {max_vars}"
            )),
            Self::InvalidClauseLiteral => {
                Some(f.write_str("invalid zero literal or non-monotone clause offset"))
            }
            Self::ConflictBudgetExceeded { budget } => {
                Some(write!(f, "SAT conflict budget ({budget}) exceeded"))
            }
            Self::StepLimitExceeded { max_steps } => Some(write!(
                f,
                "reduction or iteration step limit ({max_steps}) exceeded"
            )),
            Self::DimensionMismatch { expected, actual } => Some(write!(
                f,
                "dimension mismatch: expected {expected}, got {actual}"
            )),
            _ => None,
        }
    }
}

impl fmt::Display for LogicOrderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(res) = self.write_structural(f) {
            return res;
        }
        match *self {
            Self::OccursCheckFailed { var, term } => {
                write!(
                    f,
                    "occurs-check failed: variable {var} occurs inside term {term}"
                )
            }
            Self::DepthLimitExceeded { max_depth } => {
                write!(f, "term depth exceeded configured limit {max_depth}")
            }
            Self::SymbolClash {
                lhs_sym,
                lhs_arity,
                rhs_sym,
                rhs_arity,
            } => write!(
                f,
                "function clash: f_{lhs_sym}/{lhs_arity} vs f_{rhs_sym}/{rhs_arity}"
            ),
            Self::ConstantClash { lhs, rhs } => {
                write!(f, "constant clash: c_{lhs} != c_{rhs}")
            }
            Self::ConstantFuncClash => f.write_str("cannot unify constant with compound term"),
            Self::NotReflexive { elem } => write!(f, "relation is not reflexive at {elem}"),
            Self::NotAntisymmetric { a, b } => {
                write!(f, "relation is not antisymmetric on ({a}, {b})")
            }
            Self::NotTransitive { a, b, c } => {
                write!(f, "relation is not transitive on ({a}, {b}, {c})")
            }
            Self::NotALattice { a, b } => {
                write!(f, "poset lacks unique join or meet for ({a}, {b})")
            }
            Self::NotDistributive { a, b, c } => {
                write!(f, "lattice is not distributive on ({a}, {b}, {c})")
            }
            Self::NotMonotone => f.write_str("map is not order-preserving (monotone)"),
            Self::GaloisLawViolated { x, y } => {
                write!(f, "Galois adjunction failed at (x={x}, y={y})")
            }
            Self::NotAClosureOperator { elem } => {
                write!(f, "closure operator axiom violated at {elem}")
            }
            Self::InvalidMembership { index } => {
                write!(
                    f,
                    "fuzzy membership at index {index} must be finite in [0, 1]"
                )
            }
            _ => Ok(()),
        }
    }
}

impl core::error::Error for LogicOrderError {}

impl Diagnostic for LogicOrderError {
    fn severity(&self) -> Severity {
        Severity::Error
    }

    fn visit_fields(&self, visitor: &mut dyn DiagnosticVisitor) {
        visitor.record_str("error_type", "LogicOrderError");
        visitor.record_display("description", self);
    }
}
