// [cite:cs]
//! Tseitin `CNF` circuit-to-3CNF transformation with zero dynamic heap allocations.

use crate::error::FormalVerificationError;

/// Boolean circuit gate node for Tseitin `CNF` encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    /// Primary Boolean input variable.
    Input,
    /// Logical negation $\neg a$.
    Not(usize),
    /// Logical conjunction $a \land b$.
    And(usize, usize),
    /// Logical disjunction $a \lor b$.
    Or(usize, usize),
    /// Logical exclusive-OR $a \oplus b$.
    Xor(usize, usize),
}

/// Summary of clauses and literals written by [`tseitin_encode_in_place`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TseitinSummary {
    /// Total Boolean variables (`gates.len()`).
    pub num_vars: usize,
    /// Number of CNF clauses emitted.
    pub num_clauses: usize,
    /// Total literals written to `lits_out`.
    pub num_lits: usize,
}

#[verified_engine::verified]
fn push_clause(
    clause: &[i32],
    lits_out: &mut [i32],
    offsets_out: &mut [usize],
    lit_pos: &mut usize,
    clause_count: &mut usize,
) -> Result<(), FormalVerificationError> {
    if *lit_pos + clause.len() > lits_out.len() || *clause_count + 1 >= offsets_out.len() {
        return Err(FormalVerificationError::InvalidParameter {
            name: "out_buffers",
            reason: "Tseitin output buffers too small",
        });
    }
    lits_out[*lit_pos..*lit_pos + clause.len()].copy_from_slice(clause);
    *lit_pos += clause.len();
    *clause_count += 1;
    offsets_out[*clause_count] = *lit_pos;
    assert!(offsets_out[*clause_count] == *lit_pos, "offset sync");
    Ok(())
}

/// Encodes a Boolean circuit `gates` with asserted `root` into equisatisfiable 3-CNF
/// using Tseitin transformation with zero heap allocations.
///
/// # Errors
/// Returns [`FormalVerificationError`] if `root` or any gate input index is out of bounds or buffers are too small.
#[verified_engine::verified]
pub fn tseitin_encode_in_place(
    gates: &[Gate],
    root: usize,
    lits_out: &mut [i32],
    offsets_out: &mut [usize],
) -> Result<TseitinSummary, FormalVerificationError> {
    let n = gates.len();
    if n == 0 || root >= n || offsets_out.is_empty() {
        return Err(FormalVerificationError::IndexOutOfBounds {
            index: root,
            limit: n,
        });
    }
    offsets_out[0] = 0;
    let mut lit_pos = 0_usize;
    let mut clause_count = 0_usize;
    for (idx, &gate) in gates.iter().enumerate() {
        let g = (idx + 1) as i32;
        match gate {
            Gate::Input => {}
            Gate::Not(a) => {
                if a >= n {
                    return Err(FormalVerificationError::IndexOutOfBounds { index: a, limit: n });
                }
                let la = (a + 1) as i32;
                push_clause(
                    &[-g, -la],
                    lits_out,
                    offsets_out,
                    &mut lit_pos,
                    &mut clause_count,
                )?;
                push_clause(
                    &[g, la],
                    lits_out,
                    offsets_out,
                    &mut lit_pos,
                    &mut clause_count,
                )?;
            }
            Gate::And(a, b) => {
                if a >= n || b >= n {
                    return Err(FormalVerificationError::IndexOutOfBounds {
                        index: a.max(b),
                        limit: n,
                    });
                }
                let (la, lb) = ((a + 1) as i32, (b + 1) as i32);
                push_clause(
                    &[-g, la],
                    lits_out,
                    offsets_out,
                    &mut lit_pos,
                    &mut clause_count,
                )?;
                push_clause(
                    &[-g, lb],
                    lits_out,
                    offsets_out,
                    &mut lit_pos,
                    &mut clause_count,
                )?;
                push_clause(
                    &[g, -la, -lb],
                    lits_out,
                    offsets_out,
                    &mut lit_pos,
                    &mut clause_count,
                )?;
            }
            Gate::Or(a, b) => {
                if a >= n || b >= n {
                    return Err(FormalVerificationError::IndexOutOfBounds {
                        index: a.max(b),
                        limit: n,
                    });
                }
                let (la, lb) = ((a + 1) as i32, (b + 1) as i32);
                push_clause(
                    &[g, -la],
                    lits_out,
                    offsets_out,
                    &mut lit_pos,
                    &mut clause_count,
                )?;
                push_clause(
                    &[g, -lb],
                    lits_out,
                    offsets_out,
                    &mut lit_pos,
                    &mut clause_count,
                )?;
                push_clause(
                    &[-g, la, lb],
                    lits_out,
                    offsets_out,
                    &mut lit_pos,
                    &mut clause_count,
                )?;
            }
            Gate::Xor(a, b) => {
                if a >= n || b >= n {
                    return Err(FormalVerificationError::IndexOutOfBounds {
                        index: a.max(b),
                        limit: n,
                    });
                }
                let (la, lb) = ((a + 1) as i32, (b + 1) as i32);
                push_clause(
                    &[-g, -la, -lb],
                    lits_out,
                    offsets_out,
                    &mut lit_pos,
                    &mut clause_count,
                )?;
                push_clause(
                    &[-g, la, lb],
                    lits_out,
                    offsets_out,
                    &mut lit_pos,
                    &mut clause_count,
                )?;
                push_clause(
                    &[g, -la, lb],
                    lits_out,
                    offsets_out,
                    &mut lit_pos,
                    &mut clause_count,
                )?;
                push_clause(
                    &[g, la, -lb],
                    lits_out,
                    offsets_out,
                    &mut lit_pos,
                    &mut clause_count,
                )?;
            }
        }
    }
    push_clause(
        &[(root + 1) as i32],
        lits_out,
        offsets_out,
        &mut lit_pos,
        &mut clause_count,
    )?;
    assert!(clause_count >= 1, "at least root unit clause emitted");
    Ok(TseitinSummary {
        num_vars: n,
        num_clauses: clause_count,
        num_lits: lit_pos,
    })
}
