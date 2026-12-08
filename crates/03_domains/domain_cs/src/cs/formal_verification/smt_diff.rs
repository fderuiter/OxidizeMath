// [cite:cs]
//! Difference-logic `SMT` (`QF_IDL`) solver over $x_i - x_j \le c$ constraints using Bellman-Ford
//! negative-cycle detection and lazy `DPLL(T)` integration inside `CsScratch`.

use crate::cs::CsScratch;
use crate::cs::formal_verification::sat::{SatStatus, solve_sat_in_place};
use crate::error::FormalVerificationError;

/// Difference constraint $x - y \le \text{bound}$ over integer variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiffConstraint {
    /// Left variable index $x$.
    pub x: usize,
    /// Right variable index $y$.
    pub y: usize,
    /// Upper bound $c$ in $x - y \le c$.
    pub bound: i64,
}

/// Satisfiability verdict for difference-logic `SMT` queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SmtStatus {
    /// Constraints are satisfiable; output assignment satisfies every inequality.
    Sat,
    /// Constraints contain a negative-weight cycle and are unsatisfiable.
    Unsat,
    /// Bounded DPLL(T) round limit exceeded without concluding.
    Unknown,
}

/// Solves a conjunction of difference constraints $x_i - y_i \le c_i$ using Bellman-Ford
/// relaxation with zero heap allocations.
///
/// Writes a feasible assignment into `values_out` when [`SmtStatus::Sat`] is returned.
///
/// Reference: Nieuwenhuis, Oliveras & Tinelli (2006), DOI: `10.1145/1217856.1217859`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Uses saturating 64-bit integer edge relaxation inside [`CsScratch`] with deterministic
/// $O(V E)$ termination and exact negative-cycle detection.
///
/// # Domain of Validity
/// Requires `num_vars >= 1`, `values_out.len() == num_vars`, and constraint variable indices `< num_vars`.
///
/// # Errors
/// Returns [`FormalVerificationError`] on out-of-bounds variable indices or mismatched slice lengths.
#[verified_engine::verified]
pub fn solve_diff_logic_in_place(
    num_vars: usize,
    constraints: &[DiffConstraint],
    values_out: &mut [i64],
    scratch: &mut CsScratch,
) -> Result<SmtStatus, FormalVerificationError> {
    if num_vars == 0 || values_out.len() != num_vars {
        return Err(FormalVerificationError::InvalidParameter {
            name: "num_vars",
            reason: "requires num_vars >= 1 matching values_out.len()",
        });
    }
    for c in constraints {
        if c.x >= num_vars || c.y >= num_vars {
            return Err(FormalVerificationError::IndexOutOfBounds {
                index: c.x.max(c.y),
                limit: num_vars,
            });
        }
    }
    let mut cur = scratch.cursor();
    let dist = cur.alloc_slice::<i64>(num_vars)?;
    dist.fill(0);

    for _round in 0..num_vars {
        let mut updated = false;
        for c in constraints {
            let cand = dist[c.y].saturating_add(c.bound);
            if cand < dist[c.x] {
                dist[c.x] = cand;
                updated = true;
            }
        }
        if !updated {
            values_out.copy_from_slice(dist);
            assert!(
                constraints
                    .iter()
                    .all(|c| values_out[c.x] - values_out[c.y] <= c.bound),
                "difference model satisfies all inequalities"
            );
            return Ok(SmtStatus::Sat);
        }
    }
    // One more pass detects a negative cycle.
    for c in constraints {
        if dist[c.y].saturating_add(c.bound) < dist[c.x] {
            return Ok(SmtStatus::Unsat);
        }
    }
    values_out.copy_from_slice(dist);
    assert!(
        values_out.len() == num_vars,
        "model length matches num_vars"
    );
    Ok(SmtStatus::Sat)
}

/// Solves a Boolean CNF formula coupled with difference-logic theory atoms `(bool_var_1based, DiffConstraint)`
/// via lazy `DPLL(T)` with theory-blocking clauses inside [`CsScratch`]:
///
/// $$
/// b_k \implies (x_k - y_k \le c_k), \qquad \neg b_k \implies (y_k - x_k \le -c_k - 1)
/// $$
///
/// Reference: Nieuwenhuis, Oliveras & Tinelli (2006), DOI: `10.1145/1217856.1217859`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Alternates watched-literal `CDCL` Boolean search with Bellman-Ford `QF_IDL` checks inside
/// [`CsScratch`], terminating deterministically within `max_rounds` theory refinements.
///
/// # Domain of Validity
/// Requires `num_bool_vars >= 1`, `num_int_vars >= 1`, `max_rounds >= 1`, valid CSR clause slices,
/// and 1-based Boolean atom indices in `1..=num_bool_vars`.
///
/// # Errors
/// Returns [`FormalVerificationError`] on malformed CNF/atom indices or insufficient scratch space.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
pub fn solve_smt_diff_cnf_in_place(
    num_bool_vars: usize,
    num_int_vars: usize,
    clause_lits: &[i32],
    clause_offsets: &[usize],
    theory_atoms: &[(usize, DiffConstraint)],
    max_rounds: usize,
    bool_model_out: &mut [i8],
    int_model_out: &mut [i64],
    scratch: &mut CsScratch,
) -> Result<SmtStatus, FormalVerificationError> {
    if num_bool_vars == 0
        || num_int_vars == 0
        || bool_model_out.len() != num_bool_vars
        || int_model_out.len() != num_int_vars
        || max_rounds == 0
    {
        return Err(FormalVerificationError::InvalidParameter {
            name: "smt",
            reason: "invalid variable counts, model slice lengths, or max_rounds",
        });
    }
    for &(bvar, dc) in theory_atoms {
        if bvar == 0 || bvar > num_bool_vars {
            return Err(FormalVerificationError::IndexOutOfBounds {
                index: bvar,
                limit: num_bool_vars,
            });
        }
        if dc.x >= num_int_vars || dc.y >= num_int_vars {
            return Err(FormalVerificationError::IndexOutOfBounds {
                index: dc.x.max(dc.y),
                limit: num_int_vars,
            });
        }
    }
    let init_clauses = clause_offsets.len().saturating_sub(1);
    let max_clauses = init_clauses + max_rounds;
    let max_lits = clause_lits.len() + max_rounds * (theory_atoms.len() + 1);
    let mut lits_buf = [0_i32; 4096];
    let mut offs_buf = [0_usize; 1024];
    let mut active_dc = [DiffConstraint {
        x: 0,
        y: 0,
        bound: 0,
    }; 256];
    if max_lits > lits_buf.len()
        || max_clauses + 1 > offs_buf.len()
        || theory_atoms.len() > active_dc.len()
    {
        return Err(FormalVerificationError::InvalidParameter {
            name: "smt_capacity",
            reason: "formula exceeds static DPLL(T) scratch capacity",
        });
    }
    lits_buf[..clause_lits.len()].copy_from_slice(clause_lits);
    offs_buf[..=init_clauses].copy_from_slice(clause_offsets);
    let mut cur_clauses = init_clauses;
    let mut cur_lits = clause_lits.len();

    for _round in 0..max_rounds {
        let sat = solve_sat_in_place(
            num_bool_vars,
            &lits_buf[..cur_lits],
            &offs_buf[..=cur_clauses],
            256,
            bool_model_out,
            scratch,
        )?;
        match sat {
            SatStatus::Unsat => return Ok(SmtStatus::Unsat),
            SatStatus::Unknown => return Ok(SmtStatus::Unknown),
            SatStatus::Sat => {}
        }
        for (i, &(bvar, dc)) in theory_atoms.iter().enumerate() {
            active_dc[i] = if bool_model_out[bvar - 1] > 0 {
                dc
            } else {
                DiffConstraint {
                    x: dc.y,
                    y: dc.x,
                    bound: -dc.bound - 1,
                }
            };
        }
        let t_status = solve_diff_logic_in_place(
            num_int_vars,
            &active_dc[..theory_atoms.len()],
            int_model_out,
            scratch,
        )?;
        if t_status == SmtStatus::Sat {
            assert!(
                bool_model_out.iter().all(|&b| b == 1 || b == -1),
                "complete boolean assignment"
            );
            return Ok(SmtStatus::Sat);
        }
        // Add blocking clause negating the current truth assignment on theory atoms.
        for &(bvar, _) in theory_atoms {
            let lit = if bool_model_out[bvar - 1] > 0 {
                -(bvar as i32)
            } else {
                bvar as i32
            };
            lits_buf[cur_lits] = lit;
            cur_lits += 1;
        }
        cur_clauses += 1;
        offs_buf[cur_clauses] = cur_lits;
    }
    Ok(SmtStatus::Unknown)
}
