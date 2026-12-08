// [cite:engine_symbolic]
//! Hash-consed symbolic Directed Acyclic Graph carved from [`SolverWorkspace`].

use super::node::{
    DagFunc1, DagFunc2, DagOp, MAX_DAG_DEPTH, NodeId, TAG_ADD, TAG_CLAMP, TAG_CONST, TAG_DIV,
    TAG_FUNC1, TAG_FUNC2, TAG_IMAG, TAG_MUL, TAG_NEG, TAG_POW, TAG_SUB, TAG_VAR,
    canonical_f64_bits,
};
use crate::error::SymbolicError;
use math_memory::{ByteCursor, SolverWorkspace, padded_slice_bytes};

pub(crate) const MAX_TRAVERSAL_STACK: usize = 3 * MAX_DAG_DEPTH + 1;

/// Computes a conservative byte budget for an [`ArenaDag`] of `capacity` nodes.
#[inline]
#[must_use]
pub const fn dag_workspace_bytes(capacity: usize) -> usize {
    let cap = if capacity < 8 { 8 } else { capacity };
    let hash_cap = (cap * 2).next_power_of_two();
    let memo_cap = hash_cap * 2;
    let Some(b_tags) = padded_slice_bytes::<u8>(cap) else {
        return usize::MAX;
    };
    let Some(b_sub) = padded_slice_bytes::<u8>(cap) else {
        return usize::MAX;
    };
    let Some(b_a0) = padded_slice_bytes::<u32>(cap) else {
        return usize::MAX;
    };
    let Some(b_a1) = padded_slice_bytes::<u32>(cap) else {
        return usize::MAX;
    };
    let Some(b_a2) = padded_slice_bytes::<u32>(cap) else {
        return usize::MAX;
    };
    let Some(b_payload) = padded_slice_bytes::<u64>(cap) else {
        return usize::MAX;
    };
    let Some(b_ht) = padded_slice_bytes::<u32>(hash_cap) else {
        return usize::MAX;
    };
    let Some(b_mk) = padded_slice_bytes::<u64>(memo_cap) else {
        return usize::MAX;
    };
    let Some(b_mv) = padded_slice_bytes::<u32>(memo_cap) else {
        return usize::MAX;
    };
    let Some(b_eval) = padded_slice_bytes::<f64>(cap) else {
        return usize::MAX;
    };
    let Some(b_vis) = padded_slice_bytes::<u8>(cap) else {
        return usize::MAX;
    };
    b_tags + b_sub + b_a0 + b_a1 + b_a2 + b_payload + b_ht + b_mk + b_mv + b_eval + b_vis + 256
}

/// Arena-backed, hash-consed symbolic expression DAG with zero heap allocations.
///
/// Mathematical invariant:
/// $$\forall u, v \in V:\; \operatorname{sem\_key}(u) = \operatorname{sem\_key}(v) \implies u = v, \quad \forall (u \to c) \in E:\; c < u$$
///
/// Reference: `docs/math_specs/engine_symbolic.md`.
///
/// # Stability
/// Structural hash-consing collapses identical subexpressions in $O(1)$ expected probes,
/// avoiding exponential tree duplication during symbolic differentiation.
///
/// # Domain of Validity
/// Valid for real and symbolic algebraic expressions up to `capacity` distinct canonical nodes
/// and `MAX_DAG_DEPTH` nesting depth.
#[derive(Debug)]
pub struct ArenaDag<'a> {
    pub(crate) tags: &'a mut [u8],
    pub(crate) subtags: &'a mut [u8],
    pub(crate) arg0: &'a mut [u32],
    pub(crate) arg1: &'a mut [u32],
    pub(crate) arg2: &'a mut [u32],
    pub(crate) payloads: &'a mut [u64],
    pub(crate) buckets: &'a mut [u32],
    pub(crate) memo_keys: &'a mut [u64],
    pub(crate) memo_vals: &'a mut [u32],
    pub(crate) memo_len: usize,
    pub(crate) eval_buf: &'a mut [f64],
    pub(crate) eval_state: &'a mut [u8],
    pub(crate) len: usize,
    pub(crate) zero_id: NodeId,
    pub(crate) one_id: NodeId,
    pub(crate) neg_one_id: NodeId,
}

impl<'a> ArenaDag<'a> {
    /// Carves a new hash-consed [`ArenaDag`] with `capacity` node slots from `workspace`.
    pub fn new<W: SolverWorkspace + ?Sized>(
        workspace: &'a mut W,
        capacity: usize,
    ) -> Result<Self, SymbolicError> {
        let mut cursor = workspace.cursor();
        Self::from_cursor(&mut cursor, capacity)
    }

    /// Carves a new hash-consed [`ArenaDag`] from an explicit [`ByteCursor`].
    pub fn from_cursor(
        cursor: &mut ByteCursor<'a>,
        capacity: usize,
    ) -> Result<Self, SymbolicError> {
        let cap = capacity.max(8);
        let hash_cap = (cap.checked_mul(2).ok_or(SymbolicError::CapacityExceeded {
            required: usize::MAX,
            capacity: cap,
        })?)
        .next_power_of_two();
        let memo_cap = hash_cap
            .checked_mul(2)
            .ok_or(SymbolicError::CapacityExceeded {
                required: usize::MAX,
                capacity: hash_cap,
            })?;

        let tags = cursor.alloc_slice::<u8>(cap)?;
        let subtags = cursor.alloc_slice::<u8>(cap)?;
        let arg0 = cursor.alloc_slice::<u32>(cap)?;
        let arg1 = cursor.alloc_slice::<u32>(cap)?;
        let arg2 = cursor.alloc_slice::<u32>(cap)?;
        let payloads = cursor.alloc_slice::<u64>(cap)?;
        let buckets = cursor.alloc_slice::<u32>(hash_cap)?;
        let memo_keys = cursor.alloc_slice::<u64>(memo_cap)?;
        let memo_vals = cursor.alloc_slice::<u32>(memo_cap)?;
        let eval_buf = cursor.alloc_slice::<f64>(cap)?;
        let eval_state = cursor.alloc_slice::<u8>(cap)?;
        buckets.fill(u32::MAX);

        let mut dag = Self {
            tags,
            subtags,
            arg0,
            arg1,
            arg2,
            payloads,
            buckets,
            memo_keys,
            memo_vals,
            memo_len: 0,
            eval_buf,
            eval_state,
            len: 0,
            zero_id: NodeId(0),
            one_id: NodeId(1),
            neg_one_id: NodeId(2),
        };
        dag.seed_sentinels()?;
        Ok(dag)
    }

    fn seed_sentinels(&mut self) -> Result<(), SymbolicError> {
        self.zero_id = self.constant(0.0)?;
        self.one_id = self.constant(1.0)?;
        self.neg_one_id = self.constant(-1.0)?;
        Ok(())
    }

    /// Resets the DAG back to its initial `0`, `1`, `-1` sentinel constants without reallocating.
    pub fn clear(&mut self) -> Result<(), SymbolicError> {
        self.len = 0;
        self.buckets.fill(u32::MAX);
        self.memo_keys.fill(0);
        self.memo_len = 0;
        self.seed_sentinels()
    }

    /// Number of canonicalized nodes currently interned in this DAG.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if no user nodes beyond the initial constants have been added (`len == 0` never occurs).
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum node capacity carved from the workspace.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.tags.len()
    }

    /// Returns the pre-interned constant `0.0` node.
    #[inline]
    #[must_use]
    pub const fn zero(&self) -> NodeId {
        self.zero_id
    }

    /// Returns the pre-interned constant `1.0` node.
    #[inline]
    #[must_use]
    pub const fn one(&self) -> NodeId {
        self.one_id
    }

    /// Decodes the [`DagOp`] stored at `id`.
    pub fn node(&self, id: NodeId) -> Result<DagOp, SymbolicError> {
        let idx = id.index();
        if idx >= self.len {
            return Err(SymbolicError::InvalidIndex {
                index: idx,
                len: self.len,
            });
        }
        Ok(self.decode_unchecked(idx))
    }

    #[inline]
    pub(crate) fn decode_unchecked(&self, idx: usize) -> DagOp {
        let a0 = NodeId(self.arg0[idx]);
        let a1 = NodeId(self.arg1[idx]);
        let a2 = NodeId(self.arg2[idx]);
        match self.tags[idx] {
            TAG_CONST => DagOp::Const(f64::from_bits(self.payloads[idx])),
            TAG_VAR => DagOp::Var(self.arg0[idx] as u16),
            TAG_IMAG => DagOp::ImagUnit,
            TAG_NEG => DagOp::Neg(a0),
            TAG_ADD => DagOp::Add(a0, a1),
            TAG_SUB => DagOp::Sub(a0, a1),
            TAG_MUL => DagOp::Mul(a0, a1),
            TAG_DIV => DagOp::Div(a0, a1),
            TAG_POW => DagOp::Pow(a0, a1),
            TAG_FUNC1 => {
                let f = DagFunc1::from_u8(self.subtags[idx]).unwrap_or(DagFunc1::Sin);
                DagOp::Func1(f, a0)
            }
            TAG_FUNC2 => {
                let f = DagFunc2::from_u8(self.subtags[idx]).unwrap_or(DagFunc2::Min);
                DagOp::Func2(f, a0, a1)
            }
            _ => DagOp::Clamp(a0, a1, a2),
        }
    }

    #[inline]
    pub(crate) fn const_value(&self, id: NodeId) -> Option<f64> {
        let idx = id.index();
        if idx < self.len && self.tags[idx] == TAG_CONST {
            Some(f64::from_bits(self.payloads[idx]))
        } else {
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn intern_raw(
        &mut self,
        tag: u8,
        subtag: u8,
        a0: u32,
        a1: u32,
        a2: u32,
        payload: u64,
    ) -> Result<NodeId, SymbolicError> {
        let mask = self.buckets.len() - 1;
        let mut slot = hash_raw(tag, subtag, a0, a1, a2, payload) & mask;
        for _ in 0..self.buckets.len() {
            let entry = self.buckets[slot];
            if entry == u32::MAX {
                break;
            }
            let idx = entry as usize;
            if self.tags[idx] == tag
                && self.subtags[idx] == subtag
                && self.arg0[idx] == a0
                && self.arg1[idx] == a1
                && self.arg2[idx] == a2
                && self.payloads[idx] == payload
            {
                return Ok(NodeId(entry));
            }
            slot = (slot + 1) & mask;
        }
        if self.len >= self.tags.len() {
            return Err(SymbolicError::CapacityExceeded {
                required: self.len + 1,
                capacity: self.tags.len(),
            });
        }
        let idx = self.len;
        self.tags[idx] = tag;
        self.subtags[idx] = subtag;
        self.arg0[idx] = a0;
        self.arg1[idx] = a1;
        self.arg2[idx] = a2;
        self.payloads[idx] = payload;
        self.buckets[slot] = idx as u32;
        self.len += 1;
        Ok(NodeId(idx as u32))
    }

    /// Interns a finite IEEE-754 constant node (`-0.0` normalized to `+0.0`).
    pub fn constant(&mut self, value: f64) -> Result<NodeId, SymbolicError> {
        if !value.is_finite() {
            return Err(SymbolicError::NonFiniteValue);
        }
        let bits = canonical_f64_bits(value);
        self.intern_raw(TAG_CONST, 0, 0, 0, 0, bits)
    }

    /// Interns a variable reference for slot `var_id`.
    pub fn variable(&mut self, var_id: u16) -> Result<NodeId, SymbolicError> {
        self.intern_raw(TAG_VAR, 0, u32::from(var_id), 0, 0, 0)
    }

    /// Interns the imaginary unit node $i$.
    pub fn imag_unit(&mut self) -> Result<NodeId, SymbolicError> {
        self.intern_raw(TAG_IMAG, 0, 0, 0, 0, 0)
    }

    /// Evaluates `root` iteratively at variable values `vars` without recursion or heap allocation.
    pub fn eval(&mut self, root: NodeId, vars: &[f64]) -> Result<f64, SymbolicError> {
        if root.index() >= self.len {
            return Err(SymbolicError::InvalidIndex {
                index: root.index(),
                len: self.len,
            });
        }
        self.eval_state[..self.len].fill(0);
        let mut stack = [(0u32, false, 0usize); MAX_TRAVERSAL_STACK];
        stack[0] = (root.0, false, 0);
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let (id_u32, ready, depth) = stack[sp];
            let idx = id_u32 as usize;
            if self.eval_state[idx] == 2 {
                continue;
            }
            if !ready {
                if depth >= MAX_DAG_DEPTH {
                    return Err(SymbolicError::DepthLimitExceeded {
                        limit: MAX_DAG_DEPTH,
                    });
                }
                sp = self.push_eval_children(idx, depth, &mut stack, sp)?;
            } else {
                self.eval_buf[idx] = self.eval_ready_node(idx, vars)?;
                self.eval_state[idx] = 2;
            }
        }
        Ok(self.eval_buf[root.index()])
    }

    fn push_eval_children(
        &self,
        idx: usize,
        depth: usize,
        stack: &mut [(u32, bool, usize); MAX_TRAVERSAL_STACK],
        mut sp: usize,
    ) -> Result<usize, SymbolicError> {
        if sp >= MAX_TRAVERSAL_STACK {
            return Err(SymbolicError::DepthLimitExceeded {
                limit: MAX_DAG_DEPTH,
            });
        }
        stack[sp] = (idx as u32, true, depth);
        sp += 1;
        let children: [Option<u32>; 3] = match self.tags[idx] {
            TAG_CONST | TAG_VAR | TAG_IMAG => [None, None, None],
            TAG_NEG | TAG_FUNC1 => [Some(self.arg0[idx]), None, None],
            TAG_CLAMP => [
                Some(self.arg0[idx]),
                Some(self.arg1[idx]),
                Some(self.arg2[idx]),
            ],
            _ => [Some(self.arg0[idx]), Some(self.arg1[idx]), None],
        };
        for child in children.into_iter().flatten() {
            if self.eval_state[child as usize] != 2 {
                if sp >= MAX_TRAVERSAL_STACK {
                    return Err(SymbolicError::DepthLimitExceeded {
                        limit: MAX_DAG_DEPTH,
                    });
                }
                stack[sp] = (child, false, depth + 1);
                sp += 1;
            }
        }
        Ok(sp)
    }

    fn eval_ready_node(&self, idx: usize, vars: &[f64]) -> Result<f64, SymbolicError> {
        match self.decode_unchecked(idx) {
            DagOp::Const(v) => Ok(v),
            DagOp::Var(slot) => vars
                .get(usize::from(slot))
                .copied()
                .ok_or(SymbolicError::UnknownVariable { var_id: slot }),
            DagOp::ImagUnit => Ok(f64::NAN),
            DagOp::Neg(a) => Ok(-self.eval_buf[a.index()]),
            DagOp::Add(a, b) => Ok(self.eval_buf[a.index()] + self.eval_buf[b.index()]),
            DagOp::Sub(a, b) => Ok(self.eval_buf[a.index()] - self.eval_buf[b.index()]),
            DagOp::Mul(a, b) => Ok(self.eval_buf[a.index()] * self.eval_buf[b.index()]),
            DagOp::Div(a, b) => Ok(self.eval_buf[a.index()] / self.eval_buf[b.index()]),
            DagOp::Pow(a, b) => {
                let base = self.eval_buf[a.index()];
                let exp = self.eval_buf[b.index()];
                if base.is_nan() || exp.is_nan() {
                    Ok(f64::NAN)
                } else {
                    Ok(libm::pow(base, exp))
                }
            }
            DagOp::Func1(f, a) => Ok(f.eval_f64(self.eval_buf[a.index()])),
            DagOp::Func2(f, a, b) => {
                Ok(f.eval_f64(self.eval_buf[a.index()], self.eval_buf[b.index()]))
            }
            DagOp::Clamp(x, lo, hi) => {
                let xv = self.eval_buf[x.index()];
                let lv = self.eval_buf[lo.index()];
                let hv = self.eval_buf[hi.index()];
                if xv.is_nan() || lv.is_nan() || hv.is_nan() || lv > hv {
                    Ok(f64::NAN)
                } else {
                    Ok(libm::fmin(libm::fmax(xv, lv), hv))
                }
            }
        }
    }
}

#[inline]
fn hash_raw(tag: u8, subtag: u8, a0: u32, a1: u32, a2: u32, payload: u64) -> usize {
    let mut h = 0x9e37_79b9_7f4a_7c15_u64;
    h ^= u64::from(tag) | (u64::from(subtag) << 8) | (u64::from(a0) << 16);
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= u64::from(a1) | (u64::from(a2) << 32);
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= payload ^ (payload >> 31);
    h ^= h >> 30;
    h as usize
}
