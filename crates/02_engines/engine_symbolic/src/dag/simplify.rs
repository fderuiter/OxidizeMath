// [cite:engine_symbolic]
//! Algebraic simplification, constant folding, commutative canonicalization, and factor extraction.

use super::arena_dag::ArenaDag;
use super::node::{DagOp, MAX_PRODUCT_FACTORS, NodeId, TAG_ADD, TAG_MUL, TAG_NEG};
use crate::error::SymbolicError;

impl<'a> ArenaDag<'a> {
    #[inline]
    pub(super) fn check_node(&self, id: NodeId) -> Result<(), SymbolicError> {
        if id.index() >= self.len {
            Err(SymbolicError::InvalidIndex {
                index: id.index(),
                len: self.len,
            })
        } else {
            Ok(())
        }
    }

    #[inline]
    pub(crate) fn split_coeff(&self, id: NodeId) -> (f64, Option<NodeId>) {
        match self.decode_unchecked(id.index()) {
            DagOp::Const(c) => (c, None),
            DagOp::Neg(u) => (-1.0, Some(u)),
            DagOp::Mul(lhs, rhs) => {
                if let Some(c) = self.const_value(lhs) {
                    (c, Some(rhs))
                } else {
                    (1.0, Some(id))
                }
            }
            _ => (1.0, Some(id)),
        }
    }

    pub(super) fn scale_base(&mut self, coeff: f64, base: NodeId) -> Result<NodeId, SymbolicError> {
        if !coeff.is_finite() {
            return Err(SymbolicError::NonFiniteValue);
        }
        if coeff == 0.0 {
            return if self.is_total_real(base) {
                Ok(self.zero_id)
            } else {
                self.intern_raw(TAG_MUL, 0, self.zero_id.0, base.0, 0, 0)
            };
        }
        if coeff == 1.0 {
            return Ok(base);
        }
        if coeff == -1.0 {
            return self.intern_raw(TAG_NEG, 0, base.0, 0, 0, 0);
        }
        let c_id = self.constant(coeff)?;
        self.intern_raw(TAG_MUL, 0, c_id.0, base.0, 0, 0)
    }

    /// Canonicalizes unary negation ($-0 \to 0$, $-(-u) \to u$, $-(c \cdot u) \to (-c) \cdot u$).
    pub fn neg(&mut self, a: NodeId) -> Result<NodeId, SymbolicError> {
        self.check_node(a)?;
        let (coeff, maybe_base) = self.split_coeff(a);
        match maybe_base {
            None => self.constant(-coeff),
            Some(base) => self.scale_base(-coeff, base),
        }
    }

    /// Canonicalizes subtraction via $a - b \equiv a + (-b)$.
    pub fn sub(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, SymbolicError> {
        self.check_node(a)?;
        self.check_node(b)?;
        if a == b && self.is_total_real(a) {
            return Ok(self.zero_id);
        }
        let neg_b = self.neg(b)?;
        self.add(a, neg_b)
    }

    /// Canonicalizes commutative addition with constant folding, like-term merging, and factor extraction.
    pub fn add(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, SymbolicError> {
        self.check_node(a)?;
        self.check_node(b)?;
        if a == self.zero_id {
            return Ok(b);
        }
        if b == self.zero_id {
            return Ok(a);
        }
        if let (Some(ca), Some(cb)) = (self.const_value(a), self.const_value(b)) {
            return self.constant(ca + cb);
        }
        if let Some(merged) = self.try_merge_sum_terms(a, b)? {
            return Ok(merged);
        }
        if let DagOp::Add(p, q) = self.decode_unchecked(a.index()) {
            if let Some(qb) = self.try_merge_sum_terms(q, b)? {
                return self.add(p, qb);
            }
            if let Some(pb) = self.try_merge_sum_terms(p, b)? {
                return self.add(pb, q);
            }
        }
        let (lhs, rhs) = order_add_operands(self, a, b);
        self.intern_raw(TAG_ADD, 0, lhs.0, rhs.0, 0, 0)
    }

    fn try_merge_sum_terms(
        &mut self,
        a: NodeId,
        b: NodeId,
    ) -> Result<Option<NodeId>, SymbolicError> {
        if let (Some(ca), Some(cb)) = (self.const_value(a), self.const_value(b)) {
            return self.constant(ca + cb).map(Some);
        }
        if let (DagOp::Div(na, da), DagOp::Div(nb, db)) = (
            self.decode_unchecked(a.index()),
            self.decode_unchecked(b.index()),
        ) && da == db
        {
            let num = self.add(na, nb)?;
            return self.div(num, da).map(Some);
        }
        let (ca, Some(ua)) = self.split_coeff(a) else {
            return Ok(None);
        };
        let (cb, Some(ub)) = self.split_coeff(b) else {
            return Ok(None);
        };
        if ua == ub {
            if ca + cb == 0.0 && !self.is_total_real(ua) {
                return Ok(None);
            }
            return self.scale_base(ca + cb, ua).map(Some);
        }
        self.try_factor_common_product(ca, ua, cb, ub)
    }

    fn try_factor_common_product(
        &mut self,
        ca: f64,
        ua: NodeId,
        cb: f64,
        ub: NodeId,
    ) -> Result<Option<NodeId>, SymbolicError> {
        let (fa, na) = self.collect_unit_factors(ua);
        let (fb, nb) = self.collect_unit_factors(ub);
        let mut common = [NodeId::INVALID; MAX_PRODUCT_FACTORS];
        let mut rem_a = [NodeId::INVALID; MAX_PRODUCT_FACTORS];
        let mut rem_b = [NodeId::INVALID; MAX_PRODUCT_FACTORS];
        let (mut nc, mut nra, mut nrb) = (0usize, 0usize, 0usize);
        let (mut ia, mut ib) = (0usize, 0usize);
        while ia < na && ib < nb {
            if fa[ia] == fb[ib] {
                common[nc] = fa[ia];
                nc += 1;
                ia += 1;
                ib += 1;
            } else if fa[ia] < fb[ib] {
                rem_a[nra] = fa[ia];
                nra += 1;
                ia += 1;
            } else {
                rem_b[nrb] = fb[ib];
                nrb += 1;
                ib += 1;
            }
        }
        while ia < na {
            rem_a[nra] = fa[ia];
            nra += 1;
            ia += 1;
        }
        while ib < nb {
            rem_b[nrb] = fb[ib];
            nrb += 1;
            ib += 1;
        }
        if nc == 0 {
            return Ok(None);
        }
        let shared = self.build_sorted_product(&common[..nc])?;
        let term_a = self.build_scaled_product(ca, &rem_a[..nra])?;
        let term_b = self.build_scaled_product(cb, &rem_b[..nrb])?;
        let inner = self.add(term_a, term_b)?;
        self.mul(shared, inner).map(Some)
    }

    pub(super) fn collect_unit_factors(
        &self,
        node: NodeId,
    ) -> ([NodeId; MAX_PRODUCT_FACTORS], usize) {
        let mut out = [NodeId::INVALID; MAX_PRODUCT_FACTORS];
        let mut count = 0usize;
        let mut cur = node;
        while let DagOp::Mul(lhs, rhs) = self.decode_unchecked(cur.index()) {
            if self.const_value(lhs).is_some() || count + 1 >= MAX_PRODUCT_FACTORS {
                break;
            }
            out[count] = rhs;
            count += 1;
            cur = lhs;
        }
        out[count] = cur;
        count += 1;
        sort_node_slice(&mut out[..count]);
        (out, count)
    }

    pub(super) fn build_sorted_product(
        &mut self,
        factors: &[NodeId],
    ) -> Result<NodeId, SymbolicError> {
        if factors.is_empty() {
            return Ok(self.one_id);
        }
        let mut acc = factors[0];
        for &f in &factors[1..] {
            acc = self.intern_raw(TAG_MUL, 0, acc.0, f.0, 0, 0)?;
        }
        Ok(acc)
    }

    pub(super) fn build_scaled_product(
        &mut self,
        coeff: f64,
        factors: &[NodeId],
    ) -> Result<NodeId, SymbolicError> {
        if factors.is_empty() {
            return self.constant(coeff);
        }
        let prod = self.build_sorted_product(factors)?;
        self.scale_base(coeff, prod)
    }

    /// Canonicalizes commutative multiplication with constant folding, fractions, and power merging.
    pub fn mul(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, SymbolicError> {
        self.check_node(a)?;
        self.check_node(b)?;
        if a == self.zero_id {
            return if self.is_total_real(b) {
                Ok(self.zero_id)
            } else {
                self.intern_raw(TAG_MUL, 0, self.zero_id.0, b.0, 0, 0)
            };
        }
        if b == self.zero_id {
            return if self.is_total_real(a) {
                Ok(self.zero_id)
            } else {
                self.intern_raw(TAG_MUL, 0, self.zero_id.0, a.0, 0, 0)
            };
        }
        if a == self.one_id {
            return Ok(b);
        }
        if b == self.one_id {
            return Ok(a);
        }
        if let (DagOp::Div(na, da), DagOp::Div(nb, db)) = (
            self.decode_unchecked(a.index()),
            self.decode_unchecked(b.index()),
        ) {
            let num = self.mul(na, nb)?;
            let den = self.mul(da, db)?;
            return self.div(num, den);
        }
        if let DagOp::Div(na, da) = self.decode_unchecked(a.index()) {
            let num = self.mul(na, b)?;
            return self.div(num, da);
        }
        if let DagOp::Div(nb, db) = self.decode_unchecked(b.index()) {
            let num = self.mul(a, nb)?;
            return self.div(num, db);
        }
        let (ca, ua_opt) = self.split_coeff(a);
        let (cb, ub_opt) = self.split_coeff(b);
        let coeff = ca * cb;
        match (ua_opt, ub_opt) {
            (None, None) => self.constant(coeff),
            (Some(ua), None) => self.scale_base(coeff, ua),
            (None, Some(ub)) => self.scale_base(coeff, ub),
            (Some(ua), Some(ub)) => self.mul_unit_bases(coeff, ua, ub),
        }
    }
}

#[inline]
fn order_add_operands(dag: &ArenaDag<'_>, a: NodeId, b: NodeId) -> (NodeId, NodeId) {
    let a_const = dag.const_value(a).is_some();
    let b_const = dag.const_value(b).is_some();
    if a_const && !b_const {
        (b, a)
    } else if (!a_const && b_const) || a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

#[inline]
pub(super) fn sort_node_slice(slice: &mut [NodeId]) {
    for i in 1..slice.len() {
        let key = slice[i];
        let mut j = i;
        while j > 0 && slice[j - 1] > key {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = key;
    }
}
