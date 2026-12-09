// [cite:cs]
//! Internal arena-backed clause database, watched-literal propagation, and learned-clause
//! compaction for the `CDCL` `SAT` solver.

/// Mutable CSR clause database carved from `CsScratch`.
pub(crate) struct ClauseDb<'a> {
    pub lits: &'a mut [i32],
    pub offsets: &'a mut [usize],
    pub w0: &'a mut [usize],
    pub w1: &'a mut [usize],
    pub init_clauses: usize,
    pub num_clauses: usize,
    pub lit_len: usize,
}

/// Mutable assignment trail and decision-level state carved from `CsScratch`.
pub(crate) struct TrailState<'a> {
    pub values: &'a mut [i8],
    pub levels: &'a mut [u32],
    pub reasons: &'a mut [i32],
    pub trail: &'a mut [i32],
    pub trail_lim: &'a mut [usize],
    pub trail_len: usize,
    pub qhead: usize,
    pub decision_level: u32,
}

#[inline]
pub(crate) fn eval_lit(lit: i32, values: &[i8]) -> i8 {
    let var = lit.unsigned_abs() as usize - 1;
    let val = values[var];
    if lit > 0 { val } else { -val }
}

#[verified_engine::verified]
pub(crate) fn assign_unit(lit: i32, reason_clause: i32, state: &mut TrailState<'_>) {
    let var = lit.unsigned_abs() as usize - 1;
    assert!(
        var < state.values.len() && state.trail_len < state.trail.len(),
        "valid unit assignment"
    );
    state.values[var] = if lit > 0 { 1 } else { -1 };
    state.levels[var] = state.decision_level;
    state.reasons[var] = reason_clause;
    state.trail[state.trail_len] = lit;
    state.trail_len += 1;
    assert!(state.values[var] != 0, "assigned literal is nonzero");
}

#[verified_engine::verified]
fn advance_watch(
    lits: &[i32],
    start: usize,
    clen: usize,
    other_watch: usize,
    values: &[i8],
) -> Option<usize> {
    for pos in 0..clen {
        if pos != other_watch && eval_lit(lits[start + pos], values) != -1 {
            return Some(pos);
        }
    }
    None
}

/// Checks clause `c` under its two watched literals `(w0[c], w1[c])`.
/// Returns `Ok(true)` if a unit literal was propagated, `Ok(false)` if satisfied/unresolved,
/// or `Err(c)` on conflict.
#[verified_engine::verified]
fn inspect_clause_watch(
    c: usize,
    db: &mut ClauseDb<'_>,
    state: &mut TrailState<'_>,
) -> Result<bool, usize> {
    let start = db.offsets[c];
    let clen = db.offsets[c + 1] - start;
    if clen == 0 {
        return Err(c);
    }
    if clen == 1 {
        let ev = eval_lit(db.lits[start], state.values);
        if ev == -1 {
            return Err(c);
        }
        if ev == 0 {
            assign_unit(db.lits[start], c as i32, state);
            return Ok(true);
        }
        return Ok(false);
    }
    let e0 = eval_lit(db.lits[start + db.w0[c]], state.values);
    let e1 = eval_lit(db.lits[start + db.w1[c]], state.values);
    if e0 == 1 || e1 == 1 {
        return Ok(false);
    }
    if e0 == -1
        && let Some(pos) = advance_watch(db.lits, start, clen, db.w1[c], state.values)
    {
        db.w0[c] = pos;
    }
    if eval_lit(db.lits[start + db.w1[c]], state.values) == -1
        && let Some(pos) = advance_watch(db.lits, start, clen, db.w0[c], state.values)
    {
        db.w1[c] = pos;
    }
    let f0 = eval_lit(db.lits[start + db.w0[c]], state.values);
    let f1 = eval_lit(db.lits[start + db.w1[c]], state.values);
    if f0 == -1 && f1 == -1 {
        return Err(c);
    }
    if (f0 == -1 && f1 == 0) || (f1 == -1 && f0 == 0) {
        let unit = if f0 == 0 {
            db.lits[start + db.w0[c]]
        } else {
            db.lits[start + db.w1[c]]
        };
        assign_unit(unit, c as i32, state);
        return Ok(true);
    }
    Ok(false)
}

/// Evaluates clauses using two watched literals `(w0, w1)` until fixpoint or conflict.
#[verified_engine::verified]
pub(crate) fn propagate_watched(
    db: &mut ClauseDb<'_>,
    state: &mut TrailState<'_>,
) -> Option<usize> {
    assert!(
        db.w0.len() >= db.num_clauses && db.w1.len() >= db.num_clauses,
        "watch arrays"
    );
    let max_steps = (db.num_clauses + 1) * (state.values.len() + 2);
    for _step in 0..max_steps {
        if state.qhead < state.trail_len {
            state.qhead += 1;
        }
        let mut propagated_any = false;
        for c in 0..db.num_clauses {
            match inspect_clause_watch(c, db, state) {
                Ok(true) => propagated_any = true,
                Ok(false) => {}
                Err(confl) => return Some(confl),
            }
        }
        if !propagated_any && state.qhead >= state.trail_len {
            break;
        }
    }
    None
}

/// Compacts learned clauses in-place, retaining every learned clause currently locked as a
/// propagation reason on the trail and remapping `state.reasons` to the compacted indices.
#[verified_engine::verified]
fn compact_learned_clauses(db: &mut ClauseDb<'_>, state: &mut TrailState<'_>, locked: &mut [u8]) {
    let learned_slots = db.num_clauses - db.init_clauses;
    locked[..learned_slots].fill(0);
    for i in 0..state.trail_len {
        let v = state.trail[i].unsigned_abs() as usize - 1;
        let r = state.reasons[v];
        if r >= db.init_clauses as i32 {
            locked[(r as usize) - db.init_clauses] = 1;
        }
    }
    let mut dst_clause = db.init_clauses;
    let mut dst_lit = db.offsets[db.init_clauses];
    for src in db.init_clauses..db.num_clauses {
        if locked[src - db.init_clauses] == 0 {
            continue;
        }
        let s_start = db.offsets[src];
        let s_end = db.offsets[src + 1];
        let len = s_end - s_start;
        if dst_lit != s_start {
            db.lits.copy_within(s_start..s_end, dst_lit);
        }
        db.w0[dst_clause] = db.w0[src];
        db.w1[dst_clause] = db.w1[src];
        if dst_clause != src {
            for r in state.reasons.iter_mut() {
                if *r == src as i32 {
                    *r = dst_clause as i32;
                }
            }
        }
        dst_lit += len;
        dst_clause += 1;
        db.offsets[dst_clause] = dst_lit;
    }
    db.num_clauses = dst_clause;
    db.lit_len = dst_lit;
    assert!(
        db.num_clauses <= db.init_clauses + state.trail_len,
        "compacted learned clauses bounded by trail"
    );
}

/// Backjumps the trail to `backjump`, compacts learned clauses if the arena is full, appends
/// `learned`, and assigns the asserting literal `learned[0]` with its valid clause reason.
#[verified_engine::verified]
pub(crate) fn backjump_and_learn(
    learned: &[i32],
    backjump: u32,
    db: &mut ClauseDb<'_>,
    state: &mut TrailState<'_>,
    locked: &mut [u8],
) {
    let target_trail = state.trail_lim[backjump as usize];
    while state.trail_len > target_trail {
        state.trail_len -= 1;
        let v = state.trail[state.trail_len].unsigned_abs() as usize - 1;
        state.values[v] = 0;
        state.levels[v] = 0;
        state.reasons[v] = -1;
    }
    state.qhead = state.trail_len;
    state.decision_level = backjump;

    let l_len = learned.len();
    if db.num_clauses >= db.w0.len() || db.lit_len + l_len > db.lits.len() {
        compact_learned_clauses(db, state, locked);
    }
    assert!(
        db.num_clauses < db.w0.len() && db.lit_len + l_len <= db.lits.len(),
        "learned clause fits after compaction"
    );
    let cid = db.num_clauses;
    db.lits[db.lit_len..db.lit_len + l_len].copy_from_slice(learned);
    db.lit_len += l_len;
    db.num_clauses += 1;
    db.offsets[db.num_clauses] = db.lit_len;
    db.w0[cid] = 0;
    db.w1[cid] = usize::from(l_len > 1);
    assign_unit(learned[0], cid as i32, state);
    assert!(state.decision_level == backjump, "backjump level applied");
}
