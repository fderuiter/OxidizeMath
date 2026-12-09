// [cite:cs]
//! Zero-allocation `Unsat` proof verification for `CDCL` `SAT` (RUP) and difference-logic `SMT`.

use crate::cs::CsScratch;
use crate::cs::formal_verification::cnf::CnfView;
use crate::cs::formal_verification::smt_diff::DiffConstraint;
use crate::error::FormalVerificationError;

/// Optional RUP (Reverse Unit Propagation) proof verification report for
/// [`super::sat::solve_sat_in_place`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SatProofReport {
    /// Number of conflict-learned clauses independently verified via RUP.
    pub verified_lemmas: usize,
    /// `true` when `SatStatus::Unsat` was independently certified by root-level RUP conflict.
    pub unsat_certified: bool,
}

/// Caller-provided zero-allocation output buffer for a difference-logic negative-cycle witness.
#[derive(Debug)]
pub struct DiffUnsatWitness<'a> {
    /// Output slice receiving constraint indices forming a directed negative-weight cycle.
    pub edge_indices: &'a mut [usize],
    /// Number of valid edge indices written into `edge_indices[..len]`.
    pub len: usize,
}

impl<'a> DiffUnsatWitness<'a> {
    /// Wraps a caller-provided slice for negative-cycle edge-index extraction.
    #[inline]
    #[must_use]
    pub const fn new(edge_indices: &'a mut [usize]) -> Self {
        Self {
            edge_indices,
            len: 0,
        }
    }

    /// Returns the extracted negative-cycle constraint indices.
    #[inline]
    #[must_use]
    pub fn edges(&self) -> &[usize] {
        &self.edge_indices[..self.len]
    }
}

#[inline]
fn eval_rup_lit(lit: i32, values: &[i8]) -> i8 {
    let var = lit.unsigned_abs() as usize - 1;
    let val = values[var];
    if lit > 0 { val } else { -val }
}

/// Checks whether `clause` is implied by `lits`/`offsets[..=num_clauses]` via Reverse Unit
/// Propagation (RUP): assuming every literal of `clause` is false must derive a unit-propagation
/// conflict.
#[verified_engine::verified]
pub(crate) fn check_clause_rup(
    clause: &[i32],
    num_clauses: usize,
    lits: &[i32],
    offsets: &[usize],
    rup_values: &mut [i8],
) -> bool {
    rup_values.fill(0);
    for &lit in clause {
        let neg = -lit;
        let ev = eval_rup_lit(neg, rup_values);
        if ev == -1 {
            return true; // Tautological clause is trivially RUP.
        }
        let var = neg.unsigned_abs() as usize - 1;
        rup_values[var] = if neg > 0 { 1 } else { -1 };
    }
    let max_rounds = rup_values.len().saturating_add(1);
    for _round in 0..max_rounds {
        let mut propagated = false;
        for c in 0..num_clauses {
            let mut satisfied = false;
            let mut unassigned = 0_usize;
            let mut last_unassigned = 0_i32;
            for &lit in &lits[offsets[c]..offsets[c + 1]] {
                match eval_rup_lit(lit, rup_values) {
                    1 => {
                        satisfied = true;
                        break;
                    }
                    0 => {
                        unassigned += 1;
                        last_unassigned = lit;
                    }
                    _ => {}
                }
            }
            if !satisfied {
                if unassigned == 0 {
                    assert!(offsets.len() > num_clauses, "valid clause offsets");
                    return true;
                }
                if unassigned == 1 {
                    let var = last_unassigned.unsigned_abs() as usize - 1;
                    rup_values[var] = if last_unassigned > 0 { 1 } else { -1 };
                    propagated = true;
                }
            }
        }
        if !propagated {
            break;
        }
    }
    false
}

/// Independently verifies whether `clause` has the Reverse Unit Propagation (RUP) property with
/// respect to `cnf` inside [`CsScratch`] with zero heap allocations.
///
/// # Errors
/// Returns [`FormalVerificationError`] if `clause` contains an invalid or out-of-bounds literal,
/// or if `scratch` has insufficient capacity.
#[verified_engine::verified]
pub fn verify_rup_clause_in_place(
    cnf: &CnfView<'_>,
    clause: &[i32],
    scratch: &mut CsScratch,
) -> Result<bool, FormalVerificationError> {
    for &lit in clause {
        if lit == 0 {
            return Err(FormalVerificationError::InvalidInput {
                field: "clause",
                reason: "DIMACS literal 0 is an invalid sentinel",
            });
        }
        let var = lit.unsigned_abs() as usize;
        if var > cnf.num_vars() {
            return Err(FormalVerificationError::IndexOutOfBounds {
                index: var,
                limit: cnf.num_vars(),
            });
        }
    }
    let mut cur = scratch.cursor();
    let rup_values = cur.alloc_slice::<i8>(cnf.num_vars())?;
    let verified = check_clause_rup(
        clause,
        cnf.num_clauses(),
        cnf.clause_lits(),
        cnf.clause_offsets(),
        rup_values,
    );
    assert!(rup_values.len() == cnf.num_vars(), "RUP workspace sized");
    Ok(verified)
}

/// Extracts a directed negative-weight cycle from Bellman-Ford predecessor edges into `witness`.
#[verified_engine::verified]
pub(crate) fn extract_negative_cycle(
    start_vertex: usize,
    num_vars: usize,
    constraints: &[DiffConstraint],
    pred_edge: &[usize],
    witness: &mut DiffUnsatWitness<'_>,
) -> Result<(), FormalVerificationError> {
    let mut v = start_vertex;
    for _ in 0..num_vars {
        let e = pred_edge[v];
        if e >= constraints.len() {
            return Err(FormalVerificationError::InvalidInput {
                field: "pred_edge",
                reason: "missing predecessor edge on negative cycle",
            });
        }
        v = constraints[e].y;
    }
    let cycle_start = v;
    let mut count = 0_usize;
    let mut cur = cycle_start;
    for _ in 0..num_vars {
        let e = pred_edge[cur];
        if count >= witness.edge_indices.len() {
            return Err(FormalVerificationError::InvalidParameter {
                name: "witness_out",
                reason: "witness buffer smaller than negative cycle length",
            });
        }
        witness.edge_indices[count] = e;
        count += 1;
        cur = constraints[e].y;
        if cur == cycle_start {
            break;
        }
    }
    witness.edge_indices[..count].reverse();
    witness.len = count;
    assert!(count >= 1 && count <= num_vars, "non-empty simple cycle");
    Ok(())
}

/// Independently verifies a negative-cycle edge-index certificate for difference constraints
/// $x_i - y_i \le c_i$ using exact `i128` arithmetic and zero heap allocations.
///
/// Returns `Ok(true)` if `edge_indices` is non-empty, forms a closed directed cycle
/// (`constraints[e_i].x == constraints[e_{(i+1) % k}].y`), and has a strictly negative `i128`
/// bound sum.
///
/// # Errors
/// Returns [`FormalVerificationError::IndexOutOfBounds`] if any edge index or referenced variable
/// is out of bounds, or [`FormalVerificationError::ArithmeticOverflow`] if `i128` summation overflows.
#[verified_engine::verified]
pub fn verify_diff_unsat_witness(
    num_vars: usize,
    constraints: &[DiffConstraint],
    edge_indices: &[usize],
) -> Result<bool, FormalVerificationError> {
    if edge_indices.is_empty() {
        return Ok(false);
    }
    let mut weight_sum = 0_i128;
    for (i, &e_idx) in edge_indices.iter().enumerate() {
        if e_idx >= constraints.len() {
            return Err(FormalVerificationError::IndexOutOfBounds {
                index: e_idx,
                limit: constraints.len(),
            });
        }
        let c = constraints[e_idx];
        if c.x >= num_vars || c.y >= num_vars {
            return Err(FormalVerificationError::IndexOutOfBounds {
                index: c.x.max(c.y),
                limit: num_vars,
            });
        }
        let next_idx = edge_indices[(i + 1) % edge_indices.len()];
        if next_idx >= constraints.len() {
            return Err(FormalVerificationError::IndexOutOfBounds {
                index: next_idx,
                limit: constraints.len(),
            });
        }
        if c.x != constraints[next_idx].y {
            return Ok(false);
        }
        weight_sum = weight_sum.checked_add(i128::from(c.bound)).ok_or(
            FormalVerificationError::ArithmeticOverflow {
                operation: "verify_diff_unsat_witness",
                reason: "negative-cycle weight sum overflowed i128",
            },
        )?;
    }
    assert!(!edge_indices.is_empty(), "non-empty cycle witness checked");
    Ok(weight_sum < 0)
}
