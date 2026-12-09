// [cite:cs]
//! Validated borrowed CNF formula view in Compressed Sparse Row (CSR) layout.

use crate::error::FormalVerificationError;

/// Validated Conjunctive Normal Form (CNF) formula in CSR layout.
///
/// Enforces at construction time via [`CnfView::try_new`] that:
/// - `num_vars >= 1`,
/// - `clause_offsets` is non-empty, starts at `0`, ends at `clause_lits.len()`, and is monotonic,
/// - every literal in `clause_lits` is non-zero with variable index in `1..=num_vars`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CnfView<'a> {
    num_vars: usize,
    clause_lits: &'a [i32],
    clause_offsets: &'a [usize],
}

impl<'a> CnfView<'a> {
    /// Validates and constructs a [`CnfView`] over CSR clause slices with zero heap allocations.
    ///
    /// # Errors
    /// Returns [`FormalVerificationError::InvalidInput`] if `num_vars == 0`, `clause_offsets` is
    /// empty, non-monotonic, or has mismatched endpoints, or if any literal is `0`.
    /// Returns [`FormalVerificationError::IndexOutOfBounds`] if any literal references a variable
    /// greater than `num_vars`.
    #[verified_engine::verified]
    pub fn try_new(
        num_vars: usize,
        clause_lits: &'a [i32],
        clause_offsets: &'a [usize],
    ) -> Result<Self, FormalVerificationError> {
        if num_vars == 0 {
            return Err(FormalVerificationError::InvalidInput {
                field: "num_vars",
                reason: "CNF requires at least one Boolean variable",
            });
        }
        let Some(&first) = clause_offsets.first() else {
            return Err(FormalVerificationError::InvalidInput {
                field: "clause_offsets",
                reason: "CSR offset table must be non-empty",
            });
        };
        let last = clause_offsets[clause_offsets.len() - 1];
        if first != 0 || last != clause_lits.len() {
            return Err(FormalVerificationError::InvalidInput {
                field: "clause_offsets",
                reason: "CSR offsets must start at 0 and end at clause_lits.len()",
            });
        }
        for pair in clause_offsets.windows(2) {
            if pair[0] > pair[1] {
                return Err(FormalVerificationError::InvalidInput {
                    field: "clause_offsets",
                    reason: "CSR offsets must be monotonically non-decreasing",
                });
            }
        }
        for &lit in clause_lits {
            if lit == 0 {
                return Err(FormalVerificationError::InvalidInput {
                    field: "clause_lits",
                    reason: "DIMACS literal 0 is an invalid sentinel",
                });
            }
            let var = lit.unsigned_abs() as usize;
            if var > num_vars {
                return Err(FormalVerificationError::IndexOutOfBounds {
                    index: var,
                    limit: num_vars,
                });
            }
        }
        assert!(
            !clause_offsets.is_empty() && clause_offsets[0] == 0,
            "validated CSR CNF offsets"
        );
        Ok(Self {
            num_vars,
            clause_lits,
            clause_offsets,
        })
    }

    /// Returns the number of Boolean variables (`1..=num_vars`).
    #[inline]
    #[must_use]
    pub const fn num_vars(&self) -> usize {
        self.num_vars
    }

    /// Returns the number of clauses in the formula.
    #[inline]
    #[must_use]
    pub const fn num_clauses(&self) -> usize {
        self.clause_offsets.len() - 1
    }

    /// Returns the flat DIMACS literal slice.
    #[inline]
    #[must_use]
    pub const fn clause_lits(&self) -> &'a [i32] {
        self.clause_lits
    }

    /// Returns the validated monotonic CSR clause offset slice.
    #[inline]
    #[must_use]
    pub const fn clause_offsets(&self) -> &'a [usize] {
        self.clause_offsets
    }

    /// Returns the literal slice of clause `index`, or `None` if `index >= self.num_clauses()`.
    #[inline]
    #[must_use]
    pub fn clause(&self, index: usize) -> Option<&'a [i32]> {
        if index >= self.num_clauses() {
            return None;
        }
        let start = self.clause_offsets[index];
        let end = self.clause_offsets[index + 1];
        Some(&self.clause_lits[start..end])
    }
}
