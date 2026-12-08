// [cite:engine_symbolic]
//! Memoized iterative partial differentiation over [`ArenaDag`] with zero call-stack recursion.

use super::arena_dag::{ArenaDag, MAX_TRAVERSAL_STACK};
use super::node::{DagFunc1, DagFunc2, DagOp, MAX_DAG_DEPTH, NodeId};
use crate::error::SymbolicError;

const MEMO_OCCUPIED_BIT: u64 = 1_u64 << 63;

impl<'a> ArenaDag<'a> {
    /// Computes the exact symbolic partial derivative $\partial f / \partial x_{\text{wrt\_var}}$
    /// iteratively, memoizing every intermediate node derivative inside the arena hash table.
    ///
    /// Mathematical form:
    /// $$D_v(f \cdot g) = (D_v f)\cdot g + f \cdot (D_v g), \quad D_v(f(g)) = f'(g)\cdot D_v g$$
    ///
    /// Reference: `docs/math_specs/engine_symbolic.md`.
    ///
    /// # Stability
    /// Memoization ensures each distinct DAG node is differentiated at most once per variable,
    /// while canonicalization folds constants and extracts common factors on construction.
    ///
    /// # Domain of Validity
    /// Valid for smooth subexpressions up to `MAX_DAG_DEPTH`. Non-smooth `min`, `max`, and `clamp`
    /// with active variable dependence return [`SymbolicError::UnsupportedOperation`].
    pub fn differentiate(&mut self, root: NodeId, wrt_var: u16) -> Result<NodeId, SymbolicError> {
        if root.index() >= self.len {
            return Err(SymbolicError::InvalidIndex {
                index: root.index(),
                len: self.len,
            });
        }
        if let Some(cached) = self.memo_lookup(root, wrt_var) {
            return Ok(cached);
        }
        if self.memo_len * 2 >= self.memo_keys.len() {
            self.memo_keys.fill(0);
            self.memo_len = 0;
        }

        let mut stack = [(0u32, false, 0usize); MAX_TRAVERSAL_STACK];
        stack[0] = (root.0, false, 0);
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let (id_u32, ready, depth) = stack[sp];
            let id = NodeId(id_u32);
            if self.memo_lookup(id, wrt_var).is_some() {
                continue;
            }
            if !ready {
                if depth >= MAX_DAG_DEPTH {
                    return Err(SymbolicError::DepthLimitExceeded {
                        limit: MAX_DAG_DEPTH,
                    });
                }
                sp = self.push_diff_children(id, wrt_var, depth, &mut stack, sp)?;
            } else {
                let deriv = self.diff_ready_node(id, wrt_var)?;
                self.memo_insert(id, wrt_var, deriv);
            }
        }

        self.memo_lookup(root, wrt_var)
            .ok_or(SymbolicError::InvalidIndex {
                index: root.index(),
                len: self.len,
            })
    }

    fn push_diff_children(
        &self,
        id: NodeId,
        wrt_var: u16,
        depth: usize,
        stack: &mut [(u32, bool, usize); MAX_TRAVERSAL_STACK],
        mut sp: usize,
    ) -> Result<usize, SymbolicError> {
        if sp >= MAX_TRAVERSAL_STACK {
            return Err(SymbolicError::DepthLimitExceeded {
                limit: MAX_DAG_DEPTH,
            });
        }
        stack[sp] = (id.0, true, depth);
        sp += 1;
        let children: [Option<NodeId>; 3] = match self.decode_unchecked(id.index()) {
            DagOp::Const(_) | DagOp::Var(_) | DagOp::ImagUnit => [None, None, None],
            DagOp::Neg(a) | DagOp::Func1(_, a) => [Some(a), None, None],
            DagOp::Clamp(x, lo, hi) => [Some(x), Some(lo), Some(hi)],
            DagOp::Add(a, b)
            | DagOp::Sub(a, b)
            | DagOp::Mul(a, b)
            | DagOp::Div(a, b)
            | DagOp::Pow(a, b)
            | DagOp::Func2(_, a, b) => [Some(a), Some(b), None],
        };
        for child in children.into_iter().flatten() {
            if self.memo_lookup(child, wrt_var).is_none() {
                if sp >= MAX_TRAVERSAL_STACK {
                    return Err(SymbolicError::DepthLimitExceeded {
                        limit: MAX_DAG_DEPTH,
                    });
                }
                stack[sp] = (child.0, false, depth + 1);
                sp += 1;
            }
        }
        Ok(sp)
    }

    fn diff_ready_node(&mut self, id: NodeId, wrt_var: u16) -> Result<NodeId, SymbolicError> {
        match self.decode_unchecked(id.index()) {
            DagOp::Const(_) | DagOp::ImagUnit => Ok(self.zero_id),
            DagOp::Var(v) => Ok(if v == wrt_var {
                self.one_id
            } else {
                self.zero_id
            }),
            DagOp::Neg(a) => {
                let da = self.expect_memo(a, wrt_var)?;
                self.neg(da)
            }
            DagOp::Add(a, b) => {
                let da = self.expect_memo(a, wrt_var)?;
                let db = self.expect_memo(b, wrt_var)?;
                self.add(da, db)
            }
            DagOp::Sub(a, b) => {
                let da = self.expect_memo(a, wrt_var)?;
                let db = self.expect_memo(b, wrt_var)?;
                self.sub(da, db)
            }
            DagOp::Mul(a, b) => {
                let da = self.expect_memo(a, wrt_var)?;
                let db = self.expect_memo(b, wrt_var)?;
                let t1 = self.mul(da, b)?;
                let t2 = self.mul(a, db)?;
                self.add(t1, t2)
            }
            DagOp::Div(a, b) => self.diff_div(a, b, wrt_var),
            DagOp::Pow(a, b) => self.diff_pow(id, a, b, wrt_var),
            DagOp::Func1(func, a) => self.diff_func1(id, func, a, wrt_var),
            DagOp::Func2(func, a, b) => self.diff_func2(func, a, b, wrt_var),
            DagOp::Clamp(x, lo, hi) => {
                let dx = self.expect_memo(x, wrt_var)?;
                let dlo = self.expect_memo(lo, wrt_var)?;
                let dhi = self.expect_memo(hi, wrt_var)?;
                if dx == self.zero_id && dlo == self.zero_id && dhi == self.zero_id {
                    Ok(self.zero_id)
                } else {
                    Err(SymbolicError::UnsupportedOperation { op: "diff(clamp)" })
                }
            }
        }
    }

    fn diff_div(&mut self, a: NodeId, b: NodeId, wrt_var: u16) -> Result<NodeId, SymbolicError> {
        let da = self.expect_memo(a, wrt_var)?;
        let db = self.expect_memo(b, wrt_var)?;
        if db == self.zero_id {
            return self.div(da, b);
        }
        let two = self.constant(2.0)?;
        let b_sq = self.pow(b, two)?;
        if da == self.zero_id {
            let num = self.mul(a, db)?;
            let neg_num = self.neg(num)?;
            return self.div(neg_num, b_sq);
        }
        let left = self.mul(da, b)?;
        let right = self.mul(a, db)?;
        let num = self.sub(left, right)?;
        self.div(num, b_sq)
    }

    fn diff_pow(
        &mut self,
        pow_id: NodeId,
        a: NodeId,
        b: NodeId,
        wrt_var: u16,
    ) -> Result<NodeId, SymbolicError> {
        let da = self.expect_memo(a, wrt_var)?;
        let db = self.expect_memo(b, wrt_var)?;
        if da == self.zero_id && db == self.zero_id {
            return Ok(self.zero_id);
        }
        if db == self.zero_id {
            let b_minus_1 = self.sub(b, self.one_id)?;
            let a_pow = self.pow(a, b_minus_1)?;
            let coeff_pow = self.mul(b, a_pow)?;
            return self.mul(coeff_pow, da);
        }
        let ln_a = self.func1(DagFunc1::Ln, a)?;
        let log_term = self.mul(db, ln_a)?;
        if da == self.zero_id {
            return self.mul(pow_id, log_term);
        }
        let b_da = self.mul(b, da)?;
        let ratio = self.div(b_da, a)?;
        let sum = self.add(log_term, ratio)?;
        self.mul(pow_id, sum)
    }

    fn diff_func1(
        &mut self,
        node_id: NodeId,
        func: DagFunc1,
        a: NodeId,
        wrt_var: u16,
    ) -> Result<NodeId, SymbolicError> {
        let da = self.expect_memo(a, wrt_var)?;
        if da == self.zero_id {
            return Ok(self.zero_id);
        }
        let two = self.constant(2.0)?;
        let local = match func {
            DagFunc1::Sin => self.func1(DagFunc1::Cos, a)?,
            DagFunc1::Cos => {
                let s = self.func1(DagFunc1::Sin, a)?;
                self.neg(s)?
            }
            DagFunc1::Tan => {
                let c = self.func1(DagFunc1::Cos, a)?;
                let c2 = self.pow(c, two)?;
                return self.div(da, c2);
            }
            DagFunc1::Exp => node_id,
            DagFunc1::Ln => return self.div(da, a),
            DagFunc1::Log10 => {
                let ln10 = self.constant(core::f64::consts::LN_10)?;
                let denom = self.mul(ln10, a)?;
                return self.div(da, denom);
            }
            DagFunc1::Sqrt => {
                let denom = self.mul(two, node_id)?;
                return self.div(da, denom);
            }
            DagFunc1::Abs => self.div(a, node_id)?,
            DagFunc1::Sinh => self.func1(DagFunc1::Cosh, a)?,
            DagFunc1::Cosh => self.func1(DagFunc1::Sinh, a)?,
            DagFunc1::Tanh => {
                let ch = self.func1(DagFunc1::Cosh, a)?;
                let ch2 = self.pow(ch, two)?;
                return self.div(da, ch2);
            }
            DagFunc1::Asin | DagFunc1::Acos | DagFunc1::Atan => {
                return self.diff_inv_trig(func, a, da, two);
            }
            DagFunc1::Step | DagFunc1::Rect => return Ok(self.zero_id),
        };
        self.mul(local, da)
    }

    fn diff_inv_trig(
        &mut self,
        func: DagFunc1,
        a: NodeId,
        da: NodeId,
        two: NodeId,
    ) -> Result<NodeId, SymbolicError> {
        let a2 = self.pow(a, two)?;
        match func {
            DagFunc1::Asin => {
                let inside = self.sub(self.one_id, a2)?;
                let sq = self.func1(DagFunc1::Sqrt, inside)?;
                self.div(da, sq)
            }
            DagFunc1::Acos => {
                let inside = self.sub(self.one_id, a2)?;
                let sq = self.func1(DagFunc1::Sqrt, inside)?;
                let neg_da = self.neg(da)?;
                self.div(neg_da, sq)
            }
            _ => {
                let denom = self.add(self.one_id, a2)?;
                self.div(da, denom)
            }
        }
    }

    fn diff_func2(
        &mut self,
        func: DagFunc2,
        a: NodeId,
        b: NodeId,
        wrt_var: u16,
    ) -> Result<NodeId, SymbolicError> {
        let da = self.expect_memo(a, wrt_var)?;
        let db = self.expect_memo(b, wrt_var)?;
        if da == self.zero_id && db == self.zero_id {
            return Ok(self.zero_id);
        }
        match func {
            DagFunc2::Atan2 => {
                let two = self.constant(2.0)?;
                let b_da = self.mul(b, da)?;
                let a_db = self.mul(a, db)?;
                let num = self.sub(b_da, a_db)?;
                let a2 = self.pow(a, two)?;
                let b2 = self.pow(b, two)?;
                let denom = self.add(a2, b2)?;
                self.div(num, denom)
            }
            DagFunc2::Min | DagFunc2::Max => Err(SymbolicError::UnsupportedOperation {
                op: "diff(min/max)",
            }),
        }
    }

    #[inline]
    fn expect_memo(&self, id: NodeId, wrt_var: u16) -> Result<NodeId, SymbolicError> {
        self.memo_lookup(id, wrt_var)
            .ok_or(SymbolicError::InvalidIndex {
                index: id.index(),
                len: self.len,
            })
    }

    #[inline]
    fn memo_lookup(&self, id: NodeId, wrt_var: u16) -> Option<NodeId> {
        let key = encode_memo_key(id, wrt_var);
        let mask = self.memo_keys.len() - 1;
        let mut slot = hash_memo_key(key) & mask;
        for _ in 0..self.memo_keys.len() {
            let k = self.memo_keys[slot];
            if k == 0 {
                return None;
            }
            if k == key {
                return Some(NodeId(self.memo_vals[slot]));
            }
            slot = (slot + 1) & mask;
        }
        None
    }

    #[inline]
    fn memo_insert(&mut self, id: NodeId, wrt_var: u16, deriv: NodeId) {
        let key = encode_memo_key(id, wrt_var);
        let mask = self.memo_keys.len() - 1;
        let mut slot = hash_memo_key(key) & mask;
        for _ in 0..self.memo_keys.len() {
            let k = self.memo_keys[slot];
            if k == 0 || k == key {
                if k == 0 {
                    self.memo_len += 1;
                }
                self.memo_keys[slot] = key;
                self.memo_vals[slot] = deriv.0;
                return;
            }
            slot = (slot + 1) & mask;
        }
    }
}

#[inline]
const fn encode_memo_key(id: NodeId, wrt_var: u16) -> u64 {
    MEMO_OCCUPIED_BIT | ((id.0 as u64) << 16) | (wrt_var as u64)
}

#[inline]
const fn hash_memo_key(key: u64) -> usize {
    let mut h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= h >> 30;
    h as usize
}
