// [cite:pure_logic_order]
//! Iterative 2-watched-literal Davis-Putnam-Logemann-Loveland (DPLL) SAT solver.

use crate::cnf::{CnfView, Lit};
use crate::error::{LogicOrderError, LogicResult};

/// Outcome of a bounded propositional satisfiability search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SatOutcome {
    /// Formula is satisfiable; witness truth values were written to `model_out`.
    Sat,
    /// Formula is unsatisfiable over all $2^n$ Boolean assignments.
    Unsat,
}

/// Configuration for [`solve_dpll`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DpllConfig {
    /// Maximum conflicts permitted before failing closed with [`LogicOrderError::ConflictBudgetExceeded`].
    pub max_conflicts: usize,
}

impl Default for DpllConfig {
    fn default() -> Self {
        Self {
            max_conflicts: 100_000,
        }
    }
}

/// Caller-owned zero-allocation scratch workspace for [`solve_dpll`].
#[derive(Debug)]
pub struct DpllScratch<'a> {
    /// Variable assignments (`0 = unassigned`, `1 = true`, `-1 = false`), length `>= num_vars`.
    pub assign: &'a mut [i8],
    /// Implication and decision trail, length `>= num_vars`.
    pub trail: &'a mut [Lit],
    /// Trail offsets marking each decision level, length `>= num_vars`.
    pub trail_lim: &'a mut [usize],
    /// Per-level branch state (`0 = first branch`, `1 = flipped branch`), length `>= num_vars`.
    pub decision_phase: &'a mut [u8],
    /// Working mutable copy of CNF clause literals, length `>= cnf.total_literals()`.
    pub clause_lits: &'a mut [Lit],
    /// Watch-list heads indexed by literal code, length `>= 2 * num_vars`.
    pub watch_head: &'a mut [usize],
    /// Watch-list next links (`2` watcher slots per clause), length `>= 2 * cnf.num_clauses()`.
    pub watch_next: &'a mut [usize],
}

pub(crate) fn lit_val(assign: &[i8], lit: Lit) -> i8 {
    let v = assign[lit.var_index()];
    if lit.is_positive() { v } else { -v }
}

pub(crate) fn enqueue_lit(
    assign: &mut [i8],
    trail: &mut [Lit],
    trail_len: &mut usize,
    lit: Lit,
) -> bool {
    let cur = lit_val(assign, lit);
    if cur == -1 {
        return false;
    }
    if cur == 0 {
        assign[lit.var_index()] = if lit.is_positive() { 1 } else { -1 };
        trail[*trail_len] = lit;
        *trail_len += 1;
    }
    true
}

fn validate_dpll_scratch(
    cnf: &CnfView<'_>,
    scratch: &DpllScratch<'_>,
    model_out: &[bool],
) -> LogicResult<()> {
    let n = cnf.num_vars();
    let m = cnf.num_clauses();
    let lits = cnf.total_literals();
    if model_out.len() < n {
        return Err(LogicOrderError::DimensionMismatch {
            expected: n,
            actual: model_out.len(),
        });
    }
    let checks = [
        (n, scratch.assign.len()),
        (n, scratch.trail.len()),
        (n, scratch.trail_lim.len()),
        (n, scratch.decision_phase.len()),
        (lits, scratch.clause_lits.len()),
        (2 * n, scratch.watch_head.len()),
        (2 * m, scratch.watch_next.len()),
    ];
    for (req, avail) in checks {
        if avail < req {
            return Err(LogicOrderError::ScratchCapacityExceeded {
                required: req,
                available: avail,
            });
        }
    }
    Ok(())
}

fn init_dpll_watches(
    cnf: &CnfView<'_>,
    scratch: &mut DpllScratch<'_>,
    trail_len: &mut usize,
) -> LogicResult<bool> {
    let n = cnf.num_vars();
    let m = cnf.num_clauses();
    scratch.assign[..n].fill(0);
    scratch.watch_head[..2 * n].fill(usize::MAX);
    scratch.watch_next[..2 * m].fill(usize::MAX);
    let mut pos = 0usize;
    for c in 0..m {
        let src = cnf.clause(c)?;
        scratch.clause_lits[pos..pos + src.len()].copy_from_slice(src);
        if src.is_empty() {
            return Ok(false);
        }
        if src.len() == 1 {
            if !enqueue_lit(scratch.assign, scratch.trail, trail_len, src[0]) {
                return Ok(false);
            }
        } else {
            for (side, &lit) in src.iter().enumerate().take(2) {
                let node = 2 * c + side;
                let code = lit.negated().code();
                scratch.watch_next[node] = scratch.watch_head[code];
                scratch.watch_head[code] = node;
            }
        }
        pos += src.len();
    }
    Ok(true)
}

fn reattach_tail(watch_head: &mut [usize], watch_next: &mut [usize], code: usize, mut cur: usize) {
    while cur != usize::MAX {
        let nxt = watch_next[cur];
        watch_next[cur] = watch_head[code];
        watch_head[code] = cur;
        cur = nxt;
    }
}

fn propagate_dpll(
    cnf: &CnfView<'_>,
    scratch: &mut DpllScratch<'_>,
    qhead: &mut usize,
    trail_len: &mut usize,
) -> LogicResult<bool> {
    while *qhead < *trail_len {
        let p = scratch.trail[*qhead];
        *qhead += 1;
        let code = p.code();
        let mut node = scratch.watch_head[code];
        scratch.watch_head[code] = usize::MAX;
        while node != usize::MAX {
            let next_node = scratch.watch_next[node];
            let c = node / 2;
            let side = node & 1;
            let start = cnf.clause_start(c);
            let end = cnf.clause_end(c);
            let other = scratch.clause_lits[start + (1 - side)];
            if lit_val(scratch.assign, other) == 1 {
                scratch.watch_next[node] = scratch.watch_head[code];
                scratch.watch_head[code] = node;
                node = next_node;
                continue;
            }
            if let Some(rel_k) =
                ((start + 2)..end).find(|&k| lit_val(scratch.assign, scratch.clause_lits[k]) != -1)
            {
                scratch.clause_lits.swap(start + side, rel_k);
                let new_code = scratch.clause_lits[start + side].negated().code();
                scratch.watch_next[node] = scratch.watch_head[new_code];
                scratch.watch_head[new_code] = node;
                node = next_node;
                continue;
            }
            scratch.watch_next[node] = scratch.watch_head[code];
            scratch.watch_head[code] = node;
            if !enqueue_lit(scratch.assign, scratch.trail, trail_len, other) {
                reattach_tail(scratch.watch_head, scratch.watch_next, code, next_node);
                return Ok(false);
            }
            node = next_node;
        }
    }
    Ok(true)
}

fn backtrack_dpll(
    scratch: &mut DpllScratch<'_>,
    num_levels: &mut usize,
    trail_len: &mut usize,
    qhead: &mut usize,
) -> Option<Lit> {
    while *num_levels > 0 {
        let top = *num_levels - 1;
        let lim = scratch.trail_lim[top];
        let dec_lit = scratch.trail[lim];
        for k in lim..*trail_len {
            scratch.assign[scratch.trail[k].var_index()] = 0;
        }
        *trail_len = lim;
        *qhead = lim;
        if scratch.decision_phase[top] == 0 {
            scratch.decision_phase[top] = 1;
            return Some(dec_lit.negated());
        }
        *num_levels -= 1;
    }
    None
}

/// Decides CNF satisfiability via iterative 2-watched-literal DPLL search:
///
/// $$
/// \exists \sigma \in \{0, 1\}^n : \bigwedge_{C \in \mathcal{F}} \bigvee_{\ell \in C} \sigma(\ell) = 1
/// $$
///
/// Reference: Davis, Logemann & Loveland (1962), DOI: `10.1145/368273.368557`;
/// Moskewicz et al. (2001), DOI: `10.1145/378239.379017`.
///
/// # Stability
///
/// Executes strictly iteratively over caller-supplied slices with zero recursion and zero heap
/// allocations, failing closed with [`LogicOrderError::ConflictBudgetExceeded`] if conflicts exceed
/// `config.max_conflicts`.
///
/// # Domain of Validity
///
/// Valid for any well-formed [`CnfView`] whose `scratch` slices satisfy the documented variable,
/// clause, and literal capacity bounds.
pub fn solve_dpll(
    cnf: &CnfView<'_>,
    config: DpllConfig,
    scratch: &mut DpllScratch<'_>,
    model_out: &mut [bool],
) -> LogicResult<SatOutcome> {
    validate_dpll_scratch(cnf, scratch, model_out)?;
    let n = cnf.num_vars();
    if n == 0 {
        return Ok(
            if (0..cnf.num_clauses()).any(|c| cnf.clause_end(c) == cnf.clause_start(c)) {
                SatOutcome::Unsat
            } else {
                SatOutcome::Sat
            },
        );
    }
    let mut trail_len = 0usize;
    let mut qhead = 0usize;
    let mut num_levels = 0usize;
    let mut conflicts = 0usize;
    if !init_dpll_watches(cnf, scratch, &mut trail_len)? {
        return Ok(SatOutcome::Unsat);
    }
    loop {
        if !propagate_dpll(cnf, scratch, &mut qhead, &mut trail_len)? {
            conflicts += 1;
            if conflicts > config.max_conflicts {
                return Err(LogicOrderError::ConflictBudgetExceeded {
                    budget: config.max_conflicts,
                });
            }
            let Some(flipped) =
                backtrack_dpll(scratch, &mut num_levels, &mut trail_len, &mut qhead)
            else {
                return Ok(SatOutcome::Unsat);
            };
            let ok = enqueue_lit(scratch.assign, scratch.trail, &mut trail_len, flipped);
            debug_assert!(ok);
            continue;
        }
        let Some(next_var) = (0..n).find(|&v| scratch.assign[v] == 0) else {
            for (v, slot) in model_out.iter_mut().take(n).enumerate() {
                *slot = scratch.assign[v] > 0;
            }
            return Ok(SatOutcome::Sat);
        };
        scratch.trail_lim[num_levels] = trail_len;
        scratch.decision_phase[num_levels] = 0;
        num_levels += 1;
        let ok = enqueue_lit(
            scratch.assign,
            scratch.trail,
            &mut trail_len,
            Lit::pos(next_var as u32),
        );
        debug_assert!(ok);
    }
}
