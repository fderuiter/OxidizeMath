// [cite:pure_logic_order]
//! Iterative 2-watched-literal 1-UIP Conflict-Driven Clause Learning (CDCL) SAT solver.

use crate::cnf::{CnfView, Lit};
use crate::error::{LogicOrderError, LogicResult};
use crate::sat_dpll::{SatOutcome, lit_val};

/// Configuration for [`solve_cdcl`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CdclConfig {
    /// Maximum conflicts before returning [`LogicOrderError::ConflictBudgetExceeded`].
    pub max_conflicts: usize,
    /// Multiplicative VSIDS-style variable activity decay factor in `(0, 1)`.
    pub decay_factor: f64,
}

impl Default for CdclConfig {
    fn default() -> Self {
        Self {
            max_conflicts: 100_000,
            decay_factor: 0.95,
        }
    }
}

/// Execution telemetry emitted by [`solve_cdcl`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CdclStats {
    /// Total conflicts analyzed.
    pub conflicts: usize,
    /// Total branching decisions.
    pub decisions: usize,
    /// Total literal assignments placed on the trail.
    pub propagations: usize,
    /// Number of learned clauses retained in the clause database.
    pub learned_clauses: usize,
}

/// Caller-owned zero-allocation workspace for [`solve_cdcl`].
#[derive(Debug)]
pub struct CdclScratch<'a> {
    /// Truth table (`0 = unassigned`, `1 = true`, `-1 = false`), length `>= num_vars`.
    pub assign: &'a mut [i8],
    /// Decision level per variable, length `>= num_vars`.
    pub level: &'a mut [u32],
    /// Antecedent clause index (`u32::MAX` for decisions/units), length `>= num_vars`.
    pub reason: &'a mut [u32],
    /// Conflict-analysis visitation flags, length `>= num_vars`.
    pub seen: &'a mut [u8],
    /// VSIDS variable activity scores, length `>= num_vars`.
    pub activity: &'a mut [f64],
    /// Saved literal polarity per variable, length `>= num_vars`.
    pub phase: &'a mut [bool],
    /// Implication trail, length `>= num_vars`.
    pub trail: &'a mut [Lit],
    /// Decision-level boundaries in `trail`, length `>= num_vars`.
    pub trail_lim: &'a mut [usize],
    /// Mutable CSR clause offset table (`max_clauses + 1` entries; `max_clauses >= cnf.num_clauses()`).
    pub clause_offsets: &'a mut [usize],
    /// Mutable clause literal arena (`>= cnf.total_literals()` plus room for learned clauses).
    pub clause_lits: &'a mut [Lit],
    /// Watch-list heads (`2 * num_vars` entries).
    pub watch_head: &'a mut [usize],
    /// Watch-list next links (`2 * max_clauses` entries).
    pub watch_next: &'a mut [usize],
    /// Temporary buffer for 1-UIP learned clause synthesis, length `>= num_vars`.
    pub learnt_buf: &'a mut [Lit],
}

struct CdclRuntime {
    trail_len: usize,
    qhead: usize,
    dec_level: u32,
    clause_count: usize,
    lit_count: usize,
    var_inc: f64,
    stats: CdclStats,
}

fn validate_cdcl_scratch(
    cnf: &CnfView<'_>,
    s: &CdclScratch<'_>,
    model_out: &[bool],
) -> LogicResult<usize> {
    let n = cnf.num_vars();
    let m = cnf.num_clauses();
    if model_out.len() < n {
        return Err(LogicOrderError::DimensionMismatch {
            expected: n,
            actual: model_out.len(),
        });
    }
    let max_clauses = s.clause_offsets.len().saturating_sub(1);
    let checks = [
        (n, s.assign.len()),
        (n, s.level.len()),
        (n, s.reason.len()),
        (n, s.seen.len()),
        (n, s.activity.len()),
        (n, s.phase.len()),
        (n, s.trail.len()),
        (n, s.trail_lim.len()),
        (n, s.learnt_buf.len()),
        (m + 1, s.clause_offsets.len()),
        (cnf.total_literals(), s.clause_lits.len()),
        (2 * n, s.watch_head.len()),
        (2 * max_clauses, s.watch_next.len()),
    ];
    for (req, avail) in checks {
        if avail < req {
            return Err(LogicOrderError::ScratchCapacityExceeded {
                required: req,
                available: avail,
            });
        }
    }
    Ok(max_clauses)
}

fn cdcl_enqueue(s: &mut CdclScratch<'_>, rt: &mut CdclRuntime, lit: Lit, reason: u32) -> bool {
    let cur = lit_val(s.assign, lit);
    if cur == -1 {
        return false;
    }
    if cur == 0 {
        let v = lit.var_index();
        s.assign[v] = if lit.is_positive() { 1 } else { -1 };
        s.level[v] = rt.dec_level;
        s.reason[v] = reason;
        s.phase[v] = lit.is_positive();
        s.trail[rt.trail_len] = lit;
        rt.trail_len += 1;
        rt.stats.propagations += 1;
    }
    true
}

fn attach_clause_watches(s: &mut CdclScratch<'_>, cid: usize) {
    let start = s.clause_offsets[cid];
    for side in 0..2 {
        let node = 2 * cid + side;
        let code = s.clause_lits[start + side].negated().code();
        s.watch_next[node] = s.watch_head[code];
        s.watch_head[code] = node;
    }
}

fn init_cdcl(
    cnf: &CnfView<'_>,
    s: &mut CdclScratch<'_>,
    rt: &mut CdclRuntime,
    max_clauses: usize,
) -> LogicResult<bool> {
    let n = cnf.num_vars();
    s.assign[..n].fill(0);
    s.level[..n].fill(0);
    s.reason[..n].fill(u32::MAX);
    s.seen[..n].fill(0);
    s.activity[..n].fill(0.0);
    s.phase[..n].fill(true);
    s.watch_head[..2 * n].fill(usize::MAX);
    s.watch_next[..2 * max_clauses].fill(usize::MAX);
    s.clause_offsets[0] = 0;
    for c in 0..cnf.num_clauses() {
        let lits = cnf.clause(c)?;
        for &lit in lits {
            s.activity[lit.var_index()] += 1.0;
        }
        if lits.is_empty() {
            return Ok(false);
        }
        if lits.len() == 1 {
            if !cdcl_enqueue(s, rt, lits[0], u32::MAX) {
                return Ok(false);
            }
            continue;
        }
        let cid = rt.clause_count;
        s.clause_lits[rt.lit_count..rt.lit_count + lits.len()].copy_from_slice(lits);
        rt.lit_count += lits.len();
        rt.clause_count += 1;
        s.clause_offsets[rt.clause_count] = rt.lit_count;
        attach_clause_watches(s, cid);
    }
    Ok(true)
}

fn reattach_remaining(s: &mut CdclScratch<'_>, code: usize, mut cur: usize) {
    while cur != usize::MAX {
        let nxt = s.watch_next[cur];
        s.watch_next[cur] = s.watch_head[code];
        s.watch_head[code] = cur;
        cur = nxt;
    }
}

fn propagate_cdcl(s: &mut CdclScratch<'_>, rt: &mut CdclRuntime) -> Option<usize> {
    while rt.qhead < rt.trail_len {
        let p = s.trail[rt.qhead];
        rt.qhead += 1;
        let code = p.code();
        let mut node = s.watch_head[code];
        s.watch_head[code] = usize::MAX;
        while node != usize::MAX {
            let next_node = s.watch_next[node];
            let cid = node / 2;
            let side = node & 1;
            let start = s.clause_offsets[cid];
            let end = s.clause_offsets[cid + 1];
            let other = s.clause_lits[start + (1 - side)];
            if lit_val(s.assign, other) == 1 {
                s.watch_next[node] = s.watch_head[code];
                s.watch_head[code] = node;
                node = next_node;
                continue;
            }
            if let Some(k) =
                ((start + 2)..end).find(|&idx| lit_val(s.assign, s.clause_lits[idx]) != -1)
            {
                s.clause_lits.swap(start + side, k);
                let new_code = s.clause_lits[start + side].negated().code();
                s.watch_next[node] = s.watch_head[new_code];
                s.watch_head[new_code] = node;
                node = next_node;
                continue;
            }
            s.watch_next[node] = s.watch_head[code];
            s.watch_head[code] = node;
            if !cdcl_enqueue(s, rt, other, cid as u32) {
                reattach_remaining(s, code, next_node);
                return Some(cid);
            }
            node = next_node;
        }
    }
    None
}

fn bump_var(activity: &mut [f64], var: usize, inc: f64) {
    activity[var] += inc;
    if activity[var] > 1e100 {
        for score in activity.iter_mut() {
            *score *= 1e-100;
        }
    }
}

fn analyze_1uip(
    num_vars: usize,
    conflict_cid: usize,
    s: &mut CdclScratch<'_>,
    rt: &mut CdclRuntime,
) -> (usize, u32) {
    s.seen[..num_vars].fill(0);
    let mut learnt_len = 1usize;
    let mut path_c = 0usize;
    let mut cur_cid = conflict_cid;
    let mut pivot: Option<usize> = None;
    let mut ti = rt.trail_len;
    loop {
        let start = s.clause_offsets[cur_cid];
        let end = s.clause_offsets[cur_cid + 1];
        for idx in start..end {
            let q = s.clause_lits[idx];
            let v = q.var_index();
            if Some(v) == pivot || s.seen[v] != 0 || s.level[v] == 0 {
                continue;
            }
            s.seen[v] = 1;
            bump_var(&mut s.activity[..num_vars], v, rt.var_inc);
            if s.level[v] >= rt.dec_level {
                path_c += 1;
            } else {
                s.learnt_buf[learnt_len] = q;
                learnt_len += 1;
            }
        }
        while s.seen[s.trail[ti - 1].var_index()] == 0 {
            ti -= 1;
        }
        let p = s.trail[ti - 1];
        ti -= 1;
        let pv = p.var_index();
        s.seen[pv] = 0;
        path_c -= 1;
        if path_c == 0 {
            s.learnt_buf[0] = p.negated();
            break;
        }
        cur_cid = s.reason[pv] as usize;
        pivot = Some(pv);
    }
    if learnt_len == 1 {
        return (1, 0);
    }
    let mut max_i = 1usize;
    for i in 2..learnt_len {
        if s.level[s.learnt_buf[i].var_index()] > s.level[s.learnt_buf[max_i].var_index()] {
            max_i = i;
        }
    }
    s.learnt_buf.swap(1, max_i);
    let bt_level = s.level[s.learnt_buf[1].var_index()];
    (learnt_len, bt_level)
}

fn backjump_and_learn(
    s: &mut CdclScratch<'_>,
    rt: &mut CdclRuntime,
    learnt_len: usize,
    bt_level: u32,
    max_clauses: usize,
) -> LogicResult<()> {
    let lim = s.trail_lim[bt_level as usize];
    for idx in lim..rt.trail_len {
        let v = s.trail[idx].var_index();
        s.assign[v] = 0;
        s.reason[v] = u32::MAX;
    }
    rt.trail_len = lim;
    rt.qhead = lim;
    rt.dec_level = bt_level;
    let uip_lit = s.learnt_buf[0];
    if learnt_len == 1 {
        let ok = cdcl_enqueue(s, rt, uip_lit, u32::MAX);
        debug_assert!(ok);
        return Ok(());
    }
    if rt.clause_count >= max_clauses || rt.lit_count + learnt_len > s.clause_lits.len() {
        return Err(LogicOrderError::ArenaCapacityExceeded {
            capacity: s.clause_lits.len(),
        });
    }
    let cid = rt.clause_count;
    s.clause_lits[rt.lit_count..rt.lit_count + learnt_len]
        .copy_from_slice(&s.learnt_buf[..learnt_len]);
    rt.lit_count += learnt_len;
    rt.clause_count += 1;
    s.clause_offsets[rt.clause_count] = rt.lit_count;
    rt.stats.learned_clauses += 1;
    attach_clause_watches(s, cid);
    let ok = cdcl_enqueue(s, rt, uip_lit, cid as u32);
    debug_assert!(ok);
    Ok(())
}

fn pick_branch_lit(n: usize, s: &CdclScratch<'_>) -> Option<Lit> {
    let mut best_var: Option<usize> = None;
    let mut best_act = -1.0_f64;
    for v in 0..n {
        if s.assign[v] == 0 && s.activity[v] > best_act {
            best_act = s.activity[v];
            best_var = Some(v);
        }
    }
    best_var.map(|v| {
        if s.phase[v] {
            Lit::pos(v as u32)
        } else {
            Lit::neg(v as u32)
        }
    })
}

impl CdclRuntime {
    const fn new() -> Self {
        Self {
            trail_len: 0,
            qhead: 0,
            dec_level: 0,
            clause_count: 0,
            lit_count: 0,
            var_inc: 1.0,
            stats: CdclStats {
                conflicts: 0,
                decisions: 0,
                propagations: 0,
                learned_clauses: 0,
            },
        }
    }
}

/// Decides CNF satisfiability via 2-watched-literal 1-UIP Conflict-Driven Clause Learning (CDCL):
///
/// $$
/// C_{\text{learnt}} = \mathrm{Resolve}_{\text{1-UIP}}(C_{\text{conflict}}, \mathrm{reason}(\ell_k), \dots), \quad \mathcal{F} \leftarrow \mathcal{F} \land C_{\text{learnt}}
/// $$
///
/// Reference: Marques-Silva & Sakallah (1999), DOI: `10.1109/43.766723`;
/// Moskewicz et al. (2001), DOI: `10.1145/378239.379017`.
///
/// # Stability
///
/// Rescales VSIDS variable activities when magnitudes exceed $10^{100}$ to prevent IEEE-754
/// overflow, executes iteratively with zero heap allocations, and fails closed on conflict or
/// learned-clause arena exhaustion.
///
/// # Domain of Validity
///
/// Requires `0.0 < config.decay_factor < 1.0` (clamped internally to `[0.5, 0.999]` if outside)
/// and caller scratch buffers sized for `num_vars` plus expected learned clauses.
pub fn solve_cdcl(
    cnf: &CnfView<'_>,
    config: CdclConfig,
    scratch: &mut CdclScratch<'_>,
    model_out: &mut [bool],
) -> LogicResult<(SatOutcome, CdclStats)> {
    let max_clauses = validate_cdcl_scratch(cnf, scratch, model_out)?;
    let n = cnf.num_vars();
    let decay = if (0.0..1.0).contains(&config.decay_factor) && config.decay_factor > 0.0 {
        config.decay_factor
    } else {
        0.95
    };
    let mut rt = CdclRuntime::new();
    if n == 0 {
        let empty = (0..cnf.num_clauses()).any(|c| cnf.clause_end(c) == cnf.clause_start(c));
        return Ok((
            if empty {
                SatOutcome::Unsat
            } else {
                SatOutcome::Sat
            },
            rt.stats,
        ));
    }
    if !init_cdcl(cnf, scratch, &mut rt, max_clauses)? {
        return Ok((SatOutcome::Unsat, rt.stats));
    }
    loop {
        if let Some(conflict_cid) = propagate_cdcl(scratch, &mut rt) {
            rt.stats.conflicts += 1;
            if rt.dec_level == 0 {
                return Ok((SatOutcome::Unsat, rt.stats));
            }
            if rt.stats.conflicts > config.max_conflicts {
                return Err(LogicOrderError::ConflictBudgetExceeded {
                    budget: config.max_conflicts,
                });
            }
            let (learnt_len, bt_level) = analyze_1uip(n, conflict_cid, scratch, &mut rt);
            rt.var_inc /= decay;
            if rt.var_inc > 1e100 {
                rt.var_inc *= 1e-100;
            }
            backjump_and_learn(scratch, &mut rt, learnt_len, bt_level, max_clauses)?;
            continue;
        }
        let Some(dec_lit) = pick_branch_lit(n, scratch) else {
            for (v, slot) in model_out.iter_mut().take(n).enumerate() {
                *slot = scratch.assign[v] > 0;
            }
            return Ok((SatOutcome::Sat, rt.stats));
        };
        scratch.trail_lim[rt.dec_level as usize] = rt.trail_len;
        rt.dec_level += 1;
        rt.stats.decisions += 1;
        let ok = cdcl_enqueue(scratch, &mut rt, dec_lit, u32::MAX);
        debug_assert!(ok);
    }
}
