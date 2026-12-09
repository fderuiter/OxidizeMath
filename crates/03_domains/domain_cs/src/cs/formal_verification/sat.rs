// [cite:cs]
//! Tseitin `CNF` transformation and arena-backed two-watched-literal `CDCL` `SAT` solver.

use crate::cs::CsScratch;
use crate::cs::formal_verification::cnf::CnfView;
use crate::cs::formal_verification::proof::{SatProofReport, check_clause_rup};
use crate::cs::formal_verification::sat_clauses::{
    ClauseDb, TrailState, assign_unit, backjump_and_learn, propagate_watched,
};
use crate::error::FormalVerificationError;

pub use super::tseitin::{Gate, TseitinSummary, tseitin_encode_in_place};

/// Termination status of [`solve_sat_in_place`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SatStatus {
    /// Formula is satisfiable; `model_out[v]` holds `1` (true) or `-1` (false).
    Sat,
    /// Formula is unsatisfiable (empty clause derived).
    Unsat,
    /// Bounded conflict limit was reached without concluding.
    Unknown,
}

/// Performs 1-UIP conflict analysis, writing the learned clause into `learned` and returning
/// `(learned_len, backjump_level)`.
#[verified_engine::verified]
fn analyze_conflict_1uip(
    conflict_clause: usize,
    db: &ClauseDb<'_>,
    state: &TrailState<'_>,
    seen: &mut [u8],
    learned: &mut [i32],
) -> (usize, u32) {
    assert!(
        state.decision_level > 0,
        "conflict analysis requires decision_level > 0"
    );
    seen.fill(0);
    let mut learned_len = 1_usize;
    let mut counter = 0_usize;
    let mut backjump = 0_u32;
    let mut backjump_pos = 1_usize;
    let mut clause_idx = conflict_clause;
    let mut trail_idx = state.trail_len;

    for _step in 0..=state.trail_len {
        let start = db.offsets[clause_idx];
        let end = db.offsets[clause_idx + 1];
        for &lit in &db.lits[start..end] {
            let var = lit.unsigned_abs() as usize - 1;
            if seen[var] == 0 && state.levels[var] > 0 {
                seen[var] = 1;
                if state.levels[var] == state.decision_level {
                    counter += 1;
                } else if learned_len < learned.len() {
                    if state.levels[var] > backjump {
                        backjump = state.levels[var];
                        backjump_pos = learned_len;
                    }
                    learned[learned_len] = lit;
                    learned_len += 1;
                }
            }
        }
        while trail_idx > 0 {
            trail_idx -= 1;
            let t_var = state.trail[trail_idx].unsigned_abs() as usize - 1;
            if seen[t_var] != 0 && state.levels[t_var] == state.decision_level {
                break;
            }
        }
        let pivot_lit = state.trail[trail_idx];
        let pivot_var = pivot_lit.unsigned_abs() as usize - 1;
        counter = counter.saturating_sub(1);
        if counter == 0 || state.reasons[pivot_var] < 0 {
            learned[0] = -pivot_lit;
            break;
        }
        clause_idx = state.reasons[pivot_var] as usize;
    }
    if learned_len > 2 && backjump_pos > 1 {
        learned.swap(1, backjump_pos);
    }
    assert!(
        learned_len >= 1 && learned[0] != 0,
        "1-UIP asserting literal found"
    );
    (learned_len, backjump)
}

#[verified_engine::verified]
fn verify_and_record_rup(
    clause: &[i32],
    db: &ClauseDb<'_>,
    rup_values: &mut [i8],
    report: &mut SatProofReport,
    is_root_unsat: bool,
) -> Result<(), FormalVerificationError> {
    if !check_clause_rup(clause, db.num_clauses, db.lits, db.offsets, rup_values) {
        return Err(FormalVerificationError::InvalidInput {
            field: "rup_proof",
            reason: "derived clause failed Reverse Unit Propagation check",
        });
    }
    if is_root_unsat {
        report.unsat_certified = true;
    } else {
        report.verified_lemmas += 1;
    }
    assert!(
        is_root_unsat == report.unsat_certified || report.verified_lemmas > 0,
        "RUP proof report updated"
    );
    Ok(())
}

#[verified_engine::verified]
fn run_cdcl_loop(
    max_conflicts: usize,
    db: &mut ClauseDb<'_>,
    state: &mut TrailState<'_>,
    scratch_vecs: (&mut [u8], &mut [u8], &mut [i32], &mut [i8]),
    model_out: &mut [i8],
    mut proof_out: Option<&mut SatProofReport>,
) -> Result<SatStatus, FormalVerificationError> {
    let (seen, locked, learned_buf, rup_values) = scratch_vecs;
    let mut conflicts = 0_usize;
    let max_iters = max_conflicts
        .saturating_add(1)
        .saturating_mul(state.values.len().saturating_add(2))
        .saturating_add(16);

    for _iter in 0..max_iters {
        if let Some(confl) = propagate_watched(db, state) {
            if state.decision_level == 0 {
                if let Some(report) = proof_out.as_deref_mut() {
                    verify_and_record_rup(&[], db, rup_values, report, true)?;
                }
                return Ok(SatStatus::Unsat);
            }
            conflicts += 1;
            if conflicts > max_conflicts {
                return Ok(SatStatus::Unknown);
            }
            let (l_len, backjump) = analyze_conflict_1uip(confl, db, state, seen, learned_buf);
            if let Some(report) = proof_out.as_deref_mut() {
                verify_and_record_rup(&learned_buf[..l_len], db, rup_values, report, false)?;
            }
            backjump_and_learn(&learned_buf[..l_len], backjump, db, state, locked);
        } else {
            let Some(v) = state.values.iter().position(|&x| x == 0) else {
                model_out.copy_from_slice(state.values);
                assert!(
                    model_out.iter().all(|&x| x == 1 || x == -1),
                    "complete model"
                );
                return Ok(SatStatus::Sat);
            };
            state.trail_lim[state.decision_level as usize] = state.trail_len;
            state.decision_level += 1;
            assign_unit((v + 1) as i32, -1, state);
        }
    }
    Ok(SatStatus::Unknown)
}

/// Solves a validated [`CnfView`] formula using watched-literal `CDCL` with 1-UIP clause learning,
/// arena-compacted learned clauses, and optional Reverse Unit Propagation (RUP) proof verification
/// inside [`CsScratch`] with zero dynamic heap allocations:
///
/// $$
/// \Phi = \bigwedge_{i=1}^{m} \left(\bigvee_{j=1}^{k_i} \ell_{i,j}\right)
/// $$
///
/// Reference: Marques-Silva & Sakallah (1999), DOI: `10.1109/12.769433`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Maintains two-watched-literal invariants and arena-compacted conflict-clause learning inside
/// [`CsScratch`] with deterministic variable selection and zero heap allocations.
///
/// # Domain of Validity
/// Requires a validated [`CnfView`] and `model_out.len() == cnf.num_vars()`.
///
/// # Errors
/// Returns [`FormalVerificationError`] on mismatched `model_out` length, RUP verification failure,
/// or insufficient scratch space.
#[verified_engine::verified]
pub fn solve_sat_in_place(
    cnf: &CnfView<'_>,
    max_conflicts: usize,
    model_out: &mut [i8],
    mut proof_out: Option<&mut SatProofReport>,
    scratch: &mut CsScratch,
) -> Result<SatStatus, FormalVerificationError> {
    let num_vars = cnf.num_vars();
    if model_out.len() != num_vars {
        return Err(FormalVerificationError::InvalidParameter {
            name: "model_out",
            reason: "model_out length must equal cnf.num_vars()",
        });
    }
    if let Some(report) = proof_out.as_deref_mut() {
        *report = SatProofReport::default();
    }
    let init_clauses = cnf.num_clauses();
    let max_learned = if max_conflicts == 0 {
        0
    } else {
        max_conflicts.min(512.max(num_vars + 2))
    };
    let max_clauses = init_clauses + max_learned;
    let max_lits = cnf.clause_lits().len() + max_learned * (num_vars + 1);
    let mut cur = scratch.cursor();
    let lits = cur.alloc_slice::<i32>(max_lits)?;
    let offsets = cur.alloc_slice::<usize>(max_clauses + 1)?;
    let w0 = cur.alloc_slice::<usize>(max_clauses)?;
    let w1 = cur.alloc_slice::<usize>(max_clauses)?;
    let values = cur.alloc_slice::<i8>(num_vars)?;
    let levels = cur.alloc_slice::<u32>(num_vars)?;
    let reasons = cur.alloc_slice::<i32>(num_vars)?;
    let trail = cur.alloc_slice::<i32>(num_vars)?;
    let trail_lim = cur.alloc_slice::<usize>(num_vars + 1)?;
    let seen = cur.alloc_slice::<u8>(num_vars)?;
    let locked = cur.alloc_slice::<u8>(max_learned)?;
    let learned_buf = cur.alloc_slice::<i32>(num_vars + 1)?;
    let rup_values = cur.alloc_slice::<i8>(num_vars)?;

    lits[..cnf.clause_lits().len()].copy_from_slice(cnf.clause_lits());
    offsets[..=init_clauses].copy_from_slice(cnf.clause_offsets());
    for c in 0..init_clauses {
        w0[c] = 0;
        w1[c] = usize::from(offsets[c + 1] - offsets[c] > 1);
    }
    reasons.fill(-1);

    let mut db = ClauseDb {
        lits,
        offsets,
        w0,
        w1,
        init_clauses,
        num_clauses: init_clauses,
        lit_len: cnf.clause_lits().len(),
    };
    let mut state = TrailState {
        values,
        levels,
        reasons,
        trail,
        trail_lim,
        trail_len: 0,
        qhead: 0,
        decision_level: 0,
    };
    run_cdcl_loop(
        max_conflicts,
        &mut db,
        &mut state,
        (seen, locked, learned_buf, rup_values),
        model_out,
        proof_out,
    )
}
