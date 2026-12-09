// [cite:cs]
//! Difference-logic `SMT` (`QF_IDL`) solver over $x_i - x_j \le c$ constraints using exact `i128`
//! Bellman-Ford negative-cycle detection, negative-cycle witness extraction, and lazy `DPLL(T)`
//! integration inside `CsScratch`.

use crate::cs::CsScratch;
use crate::cs::formal_verification::cnf::CnfView;
use crate::cs::formal_verification::proof::{DiffUnsatWitness, extract_negative_cycle};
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

#[verified_engine::verified]
fn project_i128_model_to_i64(
    dist: &[i128],
    constraints: &[DiffConstraint],
    values_out: &mut [i64],
) -> Result<(), FormalVerificationError> {
    let mut min_val = dist[0];
    let mut max_val = dist[0];
    for &d in &dist[1..] {
        min_val = min_val.min(d);
        max_val = max_val.max(d);
    }
    let spread = max_val - min_val;
    if spread > i128::from(u64::MAX) {
        return Err(FormalVerificationError::ArithmeticOverflow {
            operation: "project_i128_model_to_i64",
            reason: "feasible difference-logic model spread exceeds i64 range",
        });
    }
    let shift = if min_val < i128::from(i64::MIN) || max_val > i128::from(i64::MAX) {
        min_val + spread / 2
    } else {
        0
    };
    for (out, &d) in values_out.iter_mut().zip(dist.iter()) {
        *out =
            i64::try_from(d - shift).map_err(|_| FormalVerificationError::ArithmeticOverflow {
                operation: "project_i128_model_to_i64",
                reason: "shifted difference-logic value out of i64 bounds",
            })?;
    }
    assert!(
        constraints.iter().all(
            |c| i128::from(values_out[c.x]) - i128::from(values_out[c.y]) <= i128::from(c.bound)
        ),
        "difference model satisfies all inequalities"
    );
    Ok(())
}

#[verified_engine::verified]
fn relax_once_i128(
    constraints: &[DiffConstraint],
    dist: &mut [i128],
    pred_edge: &mut [usize],
) -> Result<Option<usize>, FormalVerificationError> {
    let mut relaxed_node = None;
    for (e_idx, c) in constraints.iter().enumerate() {
        let cand = dist[c.y].checked_add(i128::from(c.bound)).ok_or(
            FormalVerificationError::ArithmeticOverflow {
                operation: "bellman_ford_relax",
                reason: "difference-logic distance overflowed i128",
            },
        )?;
        if cand < dist[c.x] {
            dist[c.x] = cand;
            pred_edge[c.x] = e_idx;
            relaxed_node = Some(c.x);
        }
    }
    assert!(dist.len() == pred_edge.len(), "Bellman-Ford arrays aligned");
    Ok(relaxed_node)
}

/// Solves a conjunction of difference constraints $x_i - y_i \le c_i$ using exact `i128`
/// Bellman-Ford relaxation with optional negative-cycle witness extraction and zero heap
/// allocations.
///
/// Writes a feasible assignment into `values_out` when [`SmtStatus::Sat`] is returned. When
/// [`SmtStatus::Unsat`] is returned and `witness_out` is `Some`, writes the constraint indices of
/// a negative-weight cycle into `witness_out`.
///
/// Reference: Nieuwenhuis, Oliveras & Tinelli (2006), DOI: `10.1145/1217856.1217859`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Uses exact `i128` edge relaxation inside [`CsScratch`] with deterministic $O(V E)$ termination
/// and exact negative-cycle detection even for `i64::MIN` bounds.
///
/// # Domain of Validity
/// Requires `num_vars >= 1`, `values_out.len() == num_vars`, and constraint variable indices `< num_vars`.
///
/// # Errors
/// Returns [`FormalVerificationError`] on out-of-bounds variable indices, mismatched slice lengths,
/// unrepresentable `i64` model spread (`ArithmeticOverflow`), or undersized witness/scratch buffers.
#[verified_engine::verified]
pub fn solve_diff_logic_in_place(
    num_vars: usize,
    constraints: &[DiffConstraint],
    values_out: &mut [i64],
    mut witness_out: Option<&mut DiffUnsatWitness<'_>>,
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
    if let Some(w) = witness_out.as_deref_mut() {
        w.len = 0;
    }
    let mut cur = scratch.cursor();
    let dist = cur.alloc_slice::<i128>(num_vars)?;
    let pred_edge = cur.alloc_slice::<usize>(num_vars)?;
    dist.fill(0);
    pred_edge.fill(usize::MAX);

    for _round in 0..num_vars.saturating_sub(1) {
        if relax_once_i128(constraints, dist, pred_edge)?.is_none() {
            project_i128_model_to_i64(dist, constraints, values_out)?;
            return Ok(SmtStatus::Sat);
        }
    }
    if let Some(cycle_node) = relax_once_i128(constraints, dist, pred_edge)? {
        if let Some(witness) = witness_out {
            extract_negative_cycle(cycle_node, num_vars, constraints, pred_edge, witness)?;
        }
        return Ok(SmtStatus::Unsat);
    }
    project_i128_model_to_i64(dist, constraints, values_out)?;
    Ok(SmtStatus::Sat)
}

#[verified_engine::verified]
fn validate_dpll_t_inputs(
    cnf: &CnfView<'_>,
    num_int_vars: usize,
    theory_atoms: &[(usize, DiffConstraint)],
    max_rounds: usize,
    bool_len: usize,
    int_len: usize,
) -> Result<(), FormalVerificationError> {
    if num_int_vars == 0 || bool_len != cnf.num_vars() || int_len != num_int_vars || max_rounds == 0
    {
        return Err(FormalVerificationError::InvalidParameter {
            name: "smt",
            reason: "invalid variable counts, model slice lengths, or max_rounds",
        });
    }
    for &(bvar, dc) in theory_atoms {
        if bvar == 0 || bvar > cnf.num_vars() {
            return Err(FormalVerificationError::IndexOutOfBounds {
                index: bvar,
                limit: cnf.num_vars(),
            });
        }
        if dc.x >= num_int_vars || dc.y >= num_int_vars {
            return Err(FormalVerificationError::IndexOutOfBounds {
                index: dc.x.max(dc.y),
                limit: num_int_vars,
            });
        }
    }
    assert!(num_int_vars >= 1 && max_rounds >= 1, "valid DPLL(T) bounds");
    Ok(())
}

#[verified_engine::verified]
fn build_active_diff_constraints(
    theory_atoms: &[(usize, DiffConstraint)],
    bool_model: &[i8],
    active_dc: &mut [DiffConstraint],
) {
    assert!(
        active_dc.len() >= theory_atoms.len(),
        "active constraint buffer sized"
    );
    for (i, &(bvar, dc)) in theory_atoms.iter().enumerate() {
        active_dc[i] = if bool_model[bvar - 1] > 0 {
            dc
        } else {
            DiffConstraint {
                x: dc.y,
                y: dc.x,
                bound: !dc.bound,
            }
        };
    }
}

#[verified_engine::verified]
fn append_blocking_clause(
    theory_atoms: &[(usize, DiffConstraint)],
    bool_model: &[i8],
    lits_buf: &mut [i32],
    offs_buf: &mut [usize],
    cur_lits: &mut usize,
    cur_clauses: &mut usize,
) {
    for &(bvar, _) in theory_atoms {
        let lit = if bool_model[bvar - 1] > 0 {
            -(bvar as i32)
        } else {
            bvar as i32
        };
        lits_buf[*cur_lits] = lit;
        *cur_lits += 1;
    }
    *cur_clauses += 1;
    offs_buf[*cur_clauses] = *cur_lits;
    assert!(
        offs_buf[*cur_clauses] == *cur_lits,
        "blocking clause offset"
    );
}

/// Solves a validated [`CnfView`] Boolean formula coupled with difference-logic theory atoms
/// `(bool_var_1based, DiffConstraint)` via lazy `DPLL(T)` with theory-blocking clauses inside
/// [`CsScratch`]:
///
/// $$
/// b_k \implies (x_k - y_k \le c_k), \qquad \neg b_k \implies (y_k - x_k \le \sim c_k)
/// $$
///
/// Reference: Nieuwenhuis, Oliveras & Tinelli (2006), DOI: `10.1145/1217856.1217859`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Alternates watched-literal `CDCL` Boolean search with exact `i128` Bellman-Ford `QF_IDL` checks
/// and overflow-free `!dc.bound` negation inside [`CsScratch`], terminating deterministically
/// within `max_rounds` theory refinements.
///
/// # Domain of Validity
/// Requires a validated [`CnfView`], `num_int_vars >= 1`, `max_rounds >= 1`, matching model slice
/// lengths, and 1-based Boolean atom indices in `1..=cnf.num_vars()`.
///
/// # Errors
/// Returns [`FormalVerificationError`] on malformed atom indices, capacity limits, overflow, or
/// insufficient scratch space.
#[verified_engine::verified]
pub fn solve_smt_diff_cnf_in_place(
    cnf: &CnfView<'_>,
    num_int_vars: usize,
    theory_atoms: &[(usize, DiffConstraint)],
    max_rounds: usize,
    bool_model_out: &mut [i8],
    int_model_out: &mut [i64],
    scratch: &mut CsScratch,
) -> Result<SmtStatus, FormalVerificationError> {
    validate_dpll_t_inputs(
        cnf,
        num_int_vars,
        theory_atoms,
        max_rounds,
        bool_model_out.len(),
        int_model_out.len(),
    )?;
    let init_clauses = cnf.num_clauses();
    let max_clauses = init_clauses + max_rounds;
    let max_lits = cnf.clause_lits().len() + max_rounds * (theory_atoms.len() + 1);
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
    lits_buf[..cnf.clause_lits().len()].copy_from_slice(cnf.clause_lits());
    offs_buf[..=init_clauses].copy_from_slice(cnf.clause_offsets());
    let (mut cur_clauses, mut cur_lits) = (init_clauses, cnf.clause_lits().len());

    for _round in 0..max_rounds {
        let round_cnf = CnfView::try_new(
            cnf.num_vars(),
            &lits_buf[..cur_lits],
            &offs_buf[..=cur_clauses],
        )?;
        match solve_sat_in_place(&round_cnf, 256, bool_model_out, None, scratch)? {
            SatStatus::Unsat => return Ok(SmtStatus::Unsat),
            SatStatus::Unknown => return Ok(SmtStatus::Unknown),
            SatStatus::Sat => {}
        }
        build_active_diff_constraints(theory_atoms, bool_model_out, &mut active_dc);
        let t_status = solve_diff_logic_in_place(
            num_int_vars,
            &active_dc[..theory_atoms.len()],
            int_model_out,
            None,
            scratch,
        )?;
        if t_status == SmtStatus::Sat {
            assert!(
                bool_model_out.iter().all(|&b| b == 1 || b == -1),
                "complete boolean assignment"
            );
            return Ok(SmtStatus::Sat);
        }
        append_blocking_clause(
            theory_atoms,
            bool_model_out,
            &mut lits_buf,
            &mut offs_buf,
            &mut cur_lits,
            &mut cur_clauses,
        );
    }
    Ok(SmtStatus::Unknown)
}
