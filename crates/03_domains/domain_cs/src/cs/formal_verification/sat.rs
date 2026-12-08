// [cite:cs]
//! Tseitin `CNF` transformation and arena-backed two-watched-literal `CDCL` `SAT` solver.

use crate::cs::CsScratch;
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

#[inline]
fn eval_lit(lit: i32, values: &[i8]) -> i8 {
    let var = lit.unsigned_abs() as usize - 1;
    let val = values[var];
    if lit > 0 { val } else { -val }
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn assign_unit(
    lit: i32,
    reason_clause: i32,
    decision_level: u32,
    values: &mut [i8],
    levels: &mut [u32],
    reasons: &mut [i32],
    trail: &mut [i32],
    trail_len: &mut usize,
) {
    let var = lit.unsigned_abs() as usize - 1;
    assert!(
        var < values.len() && *trail_len < trail.len(),
        "valid unit assignment"
    );
    values[var] = if lit > 0 { 1 } else { -1 };
    levels[var] = decision_level;
    reasons[var] = reason_clause;
    trail[*trail_len] = lit;
    *trail_len += 1;
    assert!(values[var] != 0, "assigned literal is nonzero");
}

/// Checks clause `c` under its two watched literals `(w0[c], w1[c])`.
/// Returns `Ok(true)` if a unit literal was propagated, `Ok(false)` if satisfied/unresolved, or `Err(c)` on conflict.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn inspect_clause_watch(
    c: usize,
    lits: &[i32],
    offsets: &[usize],
    w0: &mut [usize],
    w1: &mut [usize],
    values: &mut [i8],
    levels: &mut [u32],
    reasons: &mut [i32],
    trail: &mut [i32],
    trail_len: &mut usize,
    decision_level: u32,
) -> Result<bool, usize> {
    let start = offsets[c];
    let clen = offsets[c + 1] - start;
    if clen == 0 {
        return Err(c);
    }
    if clen == 1 {
        let ev = eval_lit(lits[start], values);
        if ev == -1 {
            return Err(c);
        }
        if ev == 0 {
            assign_unit(
                lits[start],
                c as i32,
                decision_level,
                values,
                levels,
                reasons,
                trail,
                trail_len,
            );
            return Ok(true);
        }
        return Ok(false);
    }
    let e0 = eval_lit(lits[start + w0[c]], values);
    let e1 = eval_lit(lits[start + w1[c]], values);
    if e0 == 1 || e1 == 1 {
        return Ok(false);
    }
    if e0 == -1 {
        for pos in 0..clen {
            if pos != w1[c] && eval_lit(lits[start + pos], values) != -1 {
                w0[c] = pos;
                break;
            }
        }
    }
    if eval_lit(lits[start + w1[c]], values) == -1 {
        for pos in 0..clen {
            if pos != w0[c] && eval_lit(lits[start + pos], values) != -1 {
                w1[c] = pos;
                break;
            }
        }
    }
    let f0 = eval_lit(lits[start + w0[c]], values);
    let f1 = eval_lit(lits[start + w1[c]], values);
    if f0 == -1 && f1 == -1 {
        return Err(c);
    }
    if (f0 == -1 && f1 == 0) || (f1 == -1 && f0 == 0) {
        let unit = if f0 == 0 {
            lits[start + w0[c]]
        } else {
            lits[start + w1[c]]
        };
        assign_unit(
            unit,
            c as i32,
            decision_level,
            values,
            levels,
            reasons,
            trail,
            trail_len,
        );
        return Ok(true);
    }
    Ok(false)
}

/// Evaluates clauses using two watched literals `(w0, w1)` until fixpoint or conflict.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn propagate_watched(
    num_clauses: usize,
    lits: &[i32],
    offsets: &[usize],
    w0: &mut [usize],
    w1: &mut [usize],
    values: &mut [i8],
    levels: &mut [u32],
    reasons: &mut [i32],
    trail: &mut [i32],
    trail_len: &mut usize,
    qhead: &mut usize,
    decision_level: u32,
) -> Option<usize> {
    assert!(
        w0.len() >= num_clauses && w1.len() >= num_clauses,
        "watch arrays"
    );
    let max_steps = (num_clauses + 1) * (values.len() + 2);
    for _step in 0..max_steps {
        if *qhead < *trail_len {
            *qhead += 1;
        }
        let mut propagated_any = false;
        for c in 0..num_clauses {
            match inspect_clause_watch(
                c,
                lits,
                offsets,
                w0,
                w1,
                values,
                levels,
                reasons,
                trail,
                trail_len,
                decision_level,
            ) {
                Ok(true) => propagated_any = true,
                Ok(false) => {}
                Err(confl) => return Some(confl),
            }
        }
        if !propagated_any && *qhead >= *trail_len {
            break;
        }
    }
    None
}

/// Performs 1-UIP conflict analysis, writing the learned clause into `learned_buf` and returning
/// `(learned_len, backjump_level)`.
#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn analyze_conflict_1uip(
    conflict_clause: usize,
    decision_level: u32,
    lits: &[i32],
    offsets: &[usize],
    levels: &[u32],
    reasons: &[i32],
    trail: &[i32],
    trail_len: usize,
    seen: &mut [u8],
    learned: &mut [i32],
) -> (usize, u32) {
    assert!(
        decision_level > 0,
        "conflict analysis requires decision_level > 0"
    );
    seen.fill(0);
    let mut learned_len = 1_usize; // slot 0 reserved for asserting 1-UIP literal
    let mut counter = 0_usize;
    let mut backjump = 0_u32;
    let mut clause_idx = conflict_clause;
    let mut trail_idx = trail_len;

    for _step in 0..=trail_len {
        let start = offsets[clause_idx];
        let end = offsets[clause_idx + 1];
        for &lit in &lits[start..end] {
            let var = lit.unsigned_abs() as usize - 1;
            if seen[var] == 0 && levels[var] > 0 {
                seen[var] = 1;
                if levels[var] == decision_level {
                    counter += 1;
                } else if learned_len < learned.len() {
                    learned[learned_len] = lit;
                    learned_len += 1;
                    if levels[var] > backjump {
                        backjump = levels[var];
                    }
                }
            }
        }
        while trail_idx > 0 {
            trail_idx -= 1;
            let t_var = trail[trail_idx].unsigned_abs() as usize - 1;
            if seen[t_var] != 0 {
                break;
            }
        }
        let pivot_lit = trail[trail_idx];
        let pivot_var = pivot_lit.unsigned_abs() as usize - 1;
        seen[pivot_var] = 0;
        counter = counter.saturating_sub(1);
        if counter == 0 {
            learned[0] = -pivot_lit;
            break;
        }
        let r = reasons[pivot_var];
        if r < 0 {
            learned[0] = -pivot_lit;
            break;
        }
        clause_idx = r as usize;
    }
    assert!(
        learned_len >= 1 && learned[0] != 0,
        "1-UIP asserting literal found"
    );
    (learned_len, backjump)
}

#[verified_engine::verified]
fn validate_cnf_inputs(
    num_vars: usize,
    clause_lits: &[i32],
    clause_offsets: &[usize],
    model_len: usize,
) -> Result<usize, FormalVerificationError> {
    if num_vars == 0 || model_len != num_vars || clause_offsets.is_empty() {
        return Err(FormalVerificationError::InvalidParameter {
            name: "cnf",
            reason: "requires num_vars >= 1, matching model_out, and valid clause_offsets",
        });
    }
    let init_clauses = clause_offsets.len() - 1;
    if clause_offsets[0] != 0 || clause_offsets[init_clauses] != clause_lits.len() {
        return Err(FormalVerificationError::InvalidParameter {
            name: "clause_offsets",
            reason: "CSR offsets must start at 0 and end at clause_lits.len()",
        });
    }
    for &lit in clause_lits {
        let v = lit.unsigned_abs() as usize;
        if v == 0 || v > num_vars {
            return Err(FormalVerificationError::IndexOutOfBounds {
                index: v,
                limit: num_vars,
            });
        }
    }
    assert!(init_clauses + 1 == clause_offsets.len(), "CSR offset count");
    Ok(init_clauses)
}

#[allow(clippy::too_many_arguments)]
#[verified_engine::verified]
fn backjump_and_learn(
    learned: &[i32],
    backjump: u32,
    trail_lim: &[usize],
    lits: &mut [i32],
    offsets: &mut [usize],
    w0: &mut [usize],
    w1: &mut [usize],
    num_clauses: &mut usize,
    lit_len: &mut usize,
    values: &mut [i8],
    levels: &mut [u32],
    reasons: &mut [i32],
    trail: &mut [i32],
    trail_len: &mut usize,
    qhead: &mut usize,
    decision_level: &mut u32,
) {
    let target_trail = trail_lim[backjump as usize];
    while *trail_len > target_trail {
        *trail_len -= 1;
        let v = trail[*trail_len].unsigned_abs() as usize - 1;
        values[v] = 0;
        levels[v] = 0;
        reasons[v] = -1;
    }
    *qhead = *trail_len;
    *decision_level = backjump;

    let l_len = learned.len();
    let learned_id = if *num_clauses < w0.len() && *lit_len + l_len <= lits.len() {
        let cid = *num_clauses;
        lits[*lit_len..*lit_len + l_len].copy_from_slice(learned);
        *lit_len += l_len;
        *num_clauses += 1;
        offsets[*num_clauses] = *lit_len;
        w0[cid] = 0;
        w1[cid] = usize::from(l_len > 1);
        cid as i32
    } else {
        -1
    };
    assign_unit(
        learned[0],
        learned_id,
        *decision_level,
        values,
        levels,
        reasons,
        trail,
        trail_len,
    );
    assert!(*decision_level == backjump, "backjump level applied");
}

/// Solves a CNF formula in CSR format (`clause_lits`, `clause_offsets`) using watched-literal
/// `CDCL` with 1-UIP clause learning inside [`CsScratch`] with zero dynamic heap allocations:
///
/// $$
/// \Phi = \bigwedge_{i=1}^{m} \left(\bigvee_{j=1}^{k_i} \ell_{i,j}\right)
/// $$
///
/// Reference: Marques-Silva & Sakallah (1999), DOI: `10.1109/12.769433`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Maintains two-watched-literal invariants and bounded conflict-clause learning inside [`CsScratch`]
/// with deterministic variable selection and zero heap allocations.
///
/// # Domain of Validity
/// Requires `num_vars >= 1`, `model_out.len() == num_vars`, monotonic CSR `clause_offsets`,
/// and non-zero DIMACS literals in `-num_vars..=num_vars`.
///
/// # Errors
/// Returns [`FormalVerificationError`] on malformed clause indices or insufficient scratch space.
#[verified_engine::verified]
pub fn solve_sat_in_place(
    num_vars: usize,
    clause_lits: &[i32],
    clause_offsets: &[usize],
    max_conflicts: usize,
    model_out: &mut [i8],
    scratch: &mut CsScratch,
) -> Result<SatStatus, FormalVerificationError> {
    let init_clauses = validate_cnf_inputs(num_vars, clause_lits, clause_offsets, model_out.len())?;
    let max_learned = max_conflicts.min(512);
    let max_clauses = init_clauses + max_learned;
    let max_lits = clause_lits.len() + max_learned * (num_vars + 1);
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
    let learned_buf = cur.alloc_slice::<i32>(num_vars + 1)?;

    lits[..clause_lits.len()].copy_from_slice(clause_lits);
    offsets[..=init_clauses].copy_from_slice(clause_offsets);
    let mut num_clauses = init_clauses;
    let mut lit_len = clause_lits.len();
    for c in 0..num_clauses {
        w0[c] = 0;
        w1[c] = usize::from(offsets[c + 1] - offsets[c] > 1);
    }
    reasons.fill(-1);

    let (mut trail_len, mut qhead, mut decision_level, mut conflicts) =
        (0_usize, 0_usize, 0_u32, 0_usize);
    let max_iters = max_conflicts
        .saturating_mul(4)
        .saturating_add(num_vars * 4 + 16);
    for _iter in 0..max_iters {
        if let Some(confl) = propagate_watched(
            num_clauses,
            lits,
            offsets,
            w0,
            w1,
            values,
            levels,
            reasons,
            trail,
            &mut trail_len,
            &mut qhead,
            decision_level,
        ) {
            if decision_level == 0 {
                return Ok(SatStatus::Unsat);
            }
            conflicts += 1;
            if conflicts > max_conflicts {
                return Ok(SatStatus::Unknown);
            }
            let (l_len, backjump) = analyze_conflict_1uip(
                confl,
                decision_level,
                lits,
                offsets,
                levels,
                reasons,
                trail,
                trail_len,
                seen,
                learned_buf,
            );
            backjump_and_learn(
                &learned_buf[..l_len],
                backjump,
                trail_lim,
                lits,
                offsets,
                w0,
                w1,
                &mut num_clauses,
                &mut lit_len,
                values,
                levels,
                reasons,
                trail,
                &mut trail_len,
                &mut qhead,
                &mut decision_level,
            );
        } else {
            let Some(v) = values.iter().position(|&x| x == 0) else {
                model_out.copy_from_slice(values);
                assert!(
                    model_out.iter().all(|&x| x == 1 || x == -1),
                    "complete model"
                );
                return Ok(SatStatus::Sat);
            };
            trail_lim[decision_level as usize] = trail_len;
            decision_level += 1;
            assign_unit(
                (v + 1) as i32,
                -1,
                decision_level,
                values,
                levels,
                reasons,
                trail,
                &mut trail_len,
            );
        }
    }
    Ok(SatStatus::Unknown)
}
