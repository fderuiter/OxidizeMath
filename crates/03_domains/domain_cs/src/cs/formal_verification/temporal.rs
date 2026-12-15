// [cite:cs]
//! Kripke structure `CTL` fixpoint model checking and `LTL` Büchi/lasso counterexample search.

use crate::cs::CsScratch;
use crate::error::FormalVerificationError;

/// Borrowed Kripke structure $M = (S, I, R, L)$ in CSR transition format.
#[derive(Clone, Copy, Debug)]
pub struct KripkeView<'a> {
    /// Number of states $|S|$.
    pub num_states: usize,
    /// CSR row pointers of length `num_states + 1`.
    pub row_ptr: &'a [usize],
    /// CSR successor state indices of length `row_ptr[num_states]`.
    pub col_idx: &'a [usize],
    /// Atomic proposition bitmask per state (`labels.len() == num_states`).
    pub labels: &'a [u32],
    /// Initial state flags (`initial[s] != 0` denotes $s \in I$).
    pub initial: &'a [u8],
}

/// Bottom-up DAG node for a Computation Tree Logic (`CTL`) formula.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtlNode {
    /// Constant $\top$.
    True,
    /// Atomic proposition bit index `0..32`.
    Atom(u32),
    /// Negation $\neg \varphi$.
    Not(usize),
    /// Conjunction $\varphi \land \psi$.
    And(usize, usize),
    /// Disjunction $\varphi \lor \psi$.
    Or(usize, usize),
    /// Existential next $EX\,\varphi$.
    Ex(usize),
    /// Existential until $E[\varphi\,U\,\psi]$.
    Eu(usize, usize),
    /// Existential globally $EG\,\varphi$.
    Eg(usize),
    /// Existential finally $EF\,\varphi \equiv E[\top\,U\,\varphi]$.
    Ef(usize),
    /// Universal finally $AF\,\varphi \equiv \neg EG\,\neg\varphi$.
    Af(usize),
    /// Universal globally $AG\,\varphi \equiv \neg EF\,\neg\varphi$.
    Ag(usize),
    /// Universal until $A[\varphi\,U\,\psi]$.
    Au(usize, usize),
}

/// Linear Temporal Logic (`LTL`) property over atomic proposition bitmasks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LtlProperty {
    /// Safety: $G\,p$ (every reachable state satisfies `(label & mask) == mask`).
    Globally(u32),
    /// Liveness: $F\,p$ (every infinite path from an initial state eventually satisfies `mask`).
    Eventually(u32),
    /// Persistence/recurrence: $G\,F\,p$ (every infinite path visits `mask` infinitely often).
    GloballyEventually(u32),
}

/// Outcome of [`check_ltl_in_place`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LtlCheckResult {
    /// `true` when every initial path satisfies the LTL property.
    pub holds: bool,
    /// Length of the counterexample prefix/lasso written to `witness_out[..witness_len]`.
    pub witness_len: usize,
}

#[verified_engine::verified]
fn validate_kripke(k: &KripkeView<'_>) -> Result<(), FormalVerificationError> {
    if k.num_states == 0 || k.labels.len() != k.num_states || k.initial.len() != k.num_states {
        return Err(FormalVerificationError::InvalidParameter {
            name: "kripke",
            reason: "invalid Kripke CSR dimensions",
        });
    }
    math_scalars::validate_csr_structure(k.num_states, k.num_states, k.row_ptr, k.col_idx)
        .map_err(|err| match err {
            math_scalars::CsrError::DimensionMismatch | math_scalars::CsrError::NonFiniteValue => {
                FormalVerificationError::InvalidParameter {
                    name: "kripke",
                    reason: "invalid Kripke CSR dimensions",
                }
            }
            math_scalars::CsrError::InvalidRowPtr => FormalVerificationError::InvalidParameter {
                name: "row_ptr",
                reason: "CSR row_ptr must be monotonic",
            },
            math_scalars::CsrError::ColumnOutOfBounds { col, ncols } => {
                FormalVerificationError::IndexOutOfBounds {
                    index: col,
                    limit: ncols,
                }
            }
        })?;
    assert!(k.num_states > 0, "Kripke model non-empty");
    Ok(())
}

#[verified_engine::verified]
fn ctl_eu(k: &KripkeView<'_>, phi: &[u8], psi: &[u8], out: &mut [u8]) {
    let n = k.num_states;
    assert!(
        phi.len() == n && psi.len() == n && out.len() == n,
        "EU dims"
    );
    out.copy_from_slice(psi);
    for _iter in 0..n {
        let mut changed = false;
        for s in 0..n {
            if out[s] == 0 && phi[s] != 0 {
                let start = k.row_ptr[s];
                let end = k.row_ptr[s + 1];
                if k.col_idx[start..end].iter().any(|&t| out[t] != 0) {
                    out[s] = 1;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

#[verified_engine::verified]
fn ctl_eg(k: &KripkeView<'_>, phi: &[u8], out: &mut [u8]) {
    let n = k.num_states;
    assert!(phi.len() == n && out.len() == n, "EG dims");
    out.copy_from_slice(phi);
    for _iter in 0..n {
        let mut changed = false;
        for s in 0..n {
            if out[s] != 0 {
                let start = k.row_ptr[s];
                let end = k.row_ptr[s + 1];
                if !k.col_idx[start..end].iter().any(|&t| out[t] != 0) {
                    out[s] = 0;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

#[verified_engine::verified]
fn ctl_au(k: &KripkeView<'_>, phi: &[u8], psi: &[u8], out: &mut [u8]) {
    let n = k.num_states;
    assert!(
        phi.len() == n && psi.len() == n && out.len() == n,
        "AU dims"
    );
    out.copy_from_slice(psi);
    for _iter in 0..n {
        let mut changed = false;
        for s in 0..n {
            if out[s] == 0 && phi[s] != 0 {
                let start = k.row_ptr[s];
                let end = k.row_ptr[s + 1];
                let has_succ = start < end;
                if has_succ && k.col_idx[start..end].iter().all(|&t| out[t] != 0) {
                    out[s] = 1;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

#[verified_engine::verified]
fn eval_ctl_node(
    k: &KripkeView<'_>,
    node: CtlNode,
    idx: usize,
    table: &mut [u8],
    tmp: &mut [u8],
) -> Result<(), FormalVerificationError> {
    let n = k.num_states;
    let check_ref = |r: usize| -> Result<(), FormalVerificationError> {
        if r >= idx {
            return Err(FormalVerificationError::IndexOutOfBounds {
                index: r,
                limit: idx,
            });
        }
        Ok(())
    };
    let dst_off = idx * n;
    match node {
        CtlNode::True => table[dst_off..dst_off + n].fill(1),
        CtlNode::Atom(bit) => {
            let mask = 1_u32.checked_shl(bit).unwrap_or(0);
            for s in 0..n {
                table[dst_off + s] = u8::from((k.labels[s] & mask) != 0);
            }
        }
        CtlNode::Not(a) => {
            check_ref(a)?;
            for s in 0..n {
                table[dst_off + s] = u8::from(table[math_scalars::flatten_2d_index(s, a, n)] == 0);
            }
        }
        CtlNode::And(a, b) => {
            check_ref(a)?;
            check_ref(b)?;
            for s in 0..n {
                table[dst_off + s] = u8::from(
                    table[math_scalars::flatten_2d_index(s, a, n)] != 0
                        && table[math_scalars::flatten_2d_index(s, b, n)] != 0,
                );
            }
        }
        CtlNode::Or(a, b) => {
            check_ref(a)?;
            check_ref(b)?;
            for s in 0..n {
                table[dst_off + s] = u8::from(
                    table[math_scalars::flatten_2d_index(s, a, n)] != 0
                        || table[math_scalars::flatten_2d_index(s, b, n)] != 0,
                );
            }
        }
        CtlNode::Ex(a) => {
            check_ref(a)?;
            for s in 0..n {
                let (st, en) = (k.row_ptr[s], k.row_ptr[s + 1]);
                table[dst_off + s] = u8::from(
                    k.col_idx[st..en]
                        .iter()
                        .any(|&t| table[math_scalars::flatten_2d_index(t, a, n)] != 0),
                );
            }
        }
        CtlNode::Eu(a, b) => {
            check_ref(a)?;
            check_ref(b)?;
            let (left, right) = table.split_at_mut(dst_off);
            ctl_eu(
                k,
                &left[a * n..(a + 1) * n],
                &left[b * n..(b + 1) * n],
                &mut right[..n],
            );
        }
        CtlNode::Eg(a) => {
            check_ref(a)?;
            let (left, right) = table.split_at_mut(dst_off);
            ctl_eg(k, &left[a * n..(a + 1) * n], &mut right[..n]);
        }
        CtlNode::Ef(a) => {
            check_ref(a)?;
            tmp.fill(1);
            let (left, right) = table.split_at_mut(dst_off);
            ctl_eu(k, tmp, &left[a * n..(a + 1) * n], &mut right[..n]);
        }
        CtlNode::Af(a) => {
            check_ref(a)?;
            for s in 0..n {
                tmp[s] = u8::from(table[math_scalars::flatten_2d_index(s, a, n)] == 0);
            }
            let (_, right) = table.split_at_mut(dst_off);
            ctl_eg(k, tmp, &mut right[..n]);
            for slot in &mut right[..n] {
                *slot = u8::from(*slot == 0);
            }
        }
        CtlNode::Ag(a) => {
            check_ref(a)?;
            for s in 0..n {
                tmp[s] = u8::from(table[math_scalars::flatten_2d_index(s, a, n)] == 0);
            }
            let (_, right) = table.split_at_mut(dst_off);
            ctl_eu_true(k, tmp, &mut right[..n]);
            for slot in &mut right[..n] {
                *slot = u8::from(*slot == 0);
            }
        }
        CtlNode::Au(a, b) => {
            check_ref(a)?;
            check_ref(b)?;
            let (left, right) = table.split_at_mut(dst_off);
            ctl_au(
                k,
                &left[a * n..(a + 1) * n],
                &left[b * n..(b + 1) * n],
                &mut right[..n],
            );
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn ctl_eu_true(k: &KripkeView<'_>, psi: &[u8], out: &mut [u8]) {
    let n = k.num_states;
    assert!(psi.len() == n && out.len() == n, "EF dims");
    out.copy_from_slice(psi);
    for _iter in 0..n {
        let mut changed = false;
        for s in 0..n {
            if out[s] == 0 {
                let (st, en) = (k.row_ptr[s], k.row_ptr[s + 1]);
                if k.col_idx[st..en].iter().any(|&t| out[t] != 0) {
                    out[s] = 1;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
}

/// Evaluates a bottom-up `CTL` formula DAG on `kripke` inside [`CsScratch`], writing satisfying
/// state flags to `sat_states_out` and returning whether all initial states satisfy `nodes[root]`.
///
/// # Errors
/// Returns [`FormalVerificationError`] on malformed Kripke/DAG indices or insufficient scratch.
#[verified_engine::verified]
pub fn check_ctl_in_place(
    kripke: &KripkeView<'_>,
    nodes: &[CtlNode],
    root: usize,
    sat_states_out: &mut [u8],
    scratch: &mut CsScratch,
) -> Result<bool, FormalVerificationError> {
    validate_kripke(kripke)?;
    if nodes.is_empty() || root >= nodes.len() || sat_states_out.len() != kripke.num_states {
        return Err(FormalVerificationError::IndexOutOfBounds {
            index: root,
            limit: nodes.len(),
        });
    }
    let n = kripke.num_states;
    let mut cur = scratch.cursor();
    let table = cur.alloc_slice::<u8>(nodes.len() * n)?;
    let tmp = cur.alloc_slice::<u8>(n)?;
    for (idx, &node) in nodes.iter().enumerate() {
        eval_ctl_node(kripke, node, idx, table, tmp)?;
    }
    sat_states_out.copy_from_slice(&table[root * n..(root + 1) * n]);
    let holds = (0..n).all(|s| kripke.initial[s] == 0 || sat_states_out[s] != 0);
    assert!(sat_states_out.iter().all(|&b| b <= 1), "boolean sat flags");
    Ok(holds)
}

/// Checks an [`LtlProperty`] on `kripke` via reachability and bad-cycle (lasso) detection
/// inside [`CsScratch`] with zero heap allocations.
///
/// When the property is violated, writes a counterexample state sequence into `witness_out`.
///
/// # Errors
/// Returns [`FormalVerificationError`] on malformed Kripke structure or insufficient scratch.
#[verified_engine::verified]
pub fn check_ltl_in_place(
    kripke: &KripkeView<'_>,
    property: LtlProperty,
    witness_out: &mut [usize],
    scratch: &mut CsScratch,
) -> Result<LtlCheckResult, FormalVerificationError> {
    validate_kripke(kripke)?;
    let n = kripke.num_states;
    let mut cur = scratch.cursor();
    let visited = cur.alloc_slice::<u8>(n)?;
    let parent = cur.alloc_slice::<usize>(n)?;
    let queue = cur.alloc_slice::<usize>(n)?;
    let bad_mask = cur.alloc_slice::<u8>(n)?;
    let eg_bad = cur.alloc_slice::<u8>(n)?;

    parent.fill(usize::MAX);
    let mut head = 0_usize;
    let mut tail = 0_usize;
    for (s, vis) in visited.iter_mut().enumerate().take(n) {
        if kripke.initial[s] != 0 {
            *vis = 1;
            queue[tail] = s;
            tail += 1;
        }
    }
    while head < tail {
        let s = queue[head];
        head += 1;
        let (st, en) = (kripke.row_ptr[s], kripke.row_ptr[s + 1]);
        for &t in &kripke.col_idx[st..en] {
            if visited[t] == 0 {
                visited[t] = 1;
                parent[t] = s;
                queue[tail] = t;
                tail += 1;
            }
        }
    }

    let violating_state = match property {
        LtlProperty::Globally(mask) => {
            (0..n).find(|&s| visited[s] != 0 && (kripke.labels[s] & mask) != mask)
        }
        LtlProperty::Eventually(mask) => {
            for (slot, &lbl) in bad_mask.iter_mut().zip(kripke.labels.iter()).take(n) {
                *slot = u8::from((lbl & mask) != mask);
            }
            ctl_eg(kripke, bad_mask, eg_bad);
            (0..n).find(|&s| kripke.initial[s] != 0 && eg_bad[s] != 0)
        }
        LtlProperty::GloballyEventually(mask) => {
            for (slot, &lbl) in bad_mask.iter_mut().zip(kripke.labels.iter()).take(n) {
                *slot = u8::from((lbl & mask) != mask);
            }
            ctl_eg(kripke, bad_mask, eg_bad);
            (0..n).find(|&s| visited[s] != 0 && eg_bad[s] != 0)
        }
    };

    let Some(mut cur_state) = violating_state else {
        assert!(tail <= n, "reachable set bounded");
        return Ok(LtlCheckResult {
            holds: true,
            witness_len: 0,
        });
    };
    let mut wlen = 0_usize;
    while cur_state != usize::MAX && wlen < witness_out.len() && wlen < n {
        witness_out[wlen] = cur_state;
        wlen += 1;
        cur_state = parent[cur_state];
    }
    witness_out[..wlen].reverse();
    assert!(wlen <= witness_out.len(), "witness fits buffer");
    Ok(LtlCheckResult {
        holds: false,
        witness_len: wlen,
    })
}
