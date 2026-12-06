// [cite:engine_symbolic]
//! Division, exponentiation, power-coalescing, and elementary function canonicalization for [`ArenaDag`].

use super::arena_dag::ArenaDag;
use super::node::{
    DagFunc1, DagFunc2, DagOp, MAX_PRODUCT_FACTORS, NodeId, TAG_CLAMP, TAG_DIV, TAG_FUNC1,
    TAG_FUNC2, TAG_MUL, TAG_POW,
};
use super::simplify::sort_node_slice;
use crate::error::SymbolicError;

impl<'a> ArenaDag<'a> {
    pub(super) fn mul_unit_bases(
        &mut self,
        coeff: f64,
        ua: NodeId,
        ub: NodeId,
    ) -> Result<NodeId, SymbolicError> {
        let (fa, na) = self.collect_unit_factors(ua);
        let (fb, nb) = self.collect_unit_factors(ub);
        if na + nb > MAX_PRODUCT_FACTORS {
            let (lhs, rhs) = if ua <= ub { (ua, ub) } else { (ub, ua) };
            let prod = self.intern_raw(TAG_MUL, 0, lhs.0, rhs.0, 0, 0)?;
            return self.scale_base(coeff, prod);
        }
        let mut combined = [NodeId::INVALID; MAX_PRODUCT_FACTORS];
        combined[..na].copy_from_slice(&fa[..na]);
        combined[na..na + nb].copy_from_slice(&fb[..nb]);
        let mut total = na + nb;
        sort_node_slice(&mut combined[..total]);
        total = self.coalesce_powers(&mut combined, total)?;
        self.build_scaled_product(coeff, &combined[..total])
    }

    fn coalesce_powers(
        &mut self,
        factors: &mut [NodeId; MAX_PRODUCT_FACTORS],
        len: usize,
    ) -> Result<usize, SymbolicError> {
        if len <= 1 {
            return Ok(len);
        }
        let mut write = 0usize;
        let mut idx = 0usize;
        while idx < len {
            let (base_i, exp_i) = self.base_and_exponent(factors[idx]);
            let mut acc_exp = exp_i;
            let mut next = idx + 1;
            while next < len {
                let (base_j, exp_j) = self.base_and_exponent(factors[next]);
                if base_j != base_i {
                    break;
                }
                acc_exp = self.add(acc_exp, exp_j)?;
                next += 1;
            }
            let merged = self.pow(base_i, acc_exp)?;
            if merged != self.one_id {
                factors[write] = merged;
                write += 1;
            }
            idx = next;
        }
        sort_node_slice(&mut factors[..write]);
        Ok(write)
    }

    #[inline]
    pub(crate) fn base_and_exponent(&self, id: NodeId) -> (NodeId, NodeId) {
        if let DagOp::Pow(base, exp) = self.decode_unchecked(id.index()) {
            (base, exp)
        } else {
            (id, self.one_id)
        }
    }

    /// Canonicalizes division ($0 / x \to 0$, $x / 1 \to x$, $x / x \to 1$, shared-base cancellation).
    pub fn div(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, SymbolicError> {
        self.check_node(a)?;
        self.check_node(b)?;
        if self.const_value(b) == Some(0.0) {
            return Err(SymbolicError::DivisionByZero);
        }
        if a == self.zero_id {
            return Ok(self.zero_id);
        }
        if b == self.one_id {
            return Ok(a);
        }
        if a == b {
            return Ok(self.one_id);
        }
        if let (Some(ca), Some(cb)) = (self.const_value(a), self.const_value(b)) {
            return self.constant(ca / cb);
        }
        if let DagOp::Div(na, da) = self.decode_unchecked(a.index()) {
            let den = self.mul(da, b)?;
            return self.div(na, den);
        }
        if let DagOp::Div(nb, db) = self.decode_unchecked(b.index()) {
            let num = self.mul(a, db)?;
            return self.div(num, nb);
        }
        self.simplify_fraction(a, b)
    }

    fn simplify_fraction(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, SymbolicError> {
        let (ca, Some(ua)) = self.split_coeff(a) else {
            if let (Some(ca_val), (cb, Some(ub))) = (self.const_value(a), self.split_coeff(b)) {
                let c_id = self.constant(ca_val / cb)?;
                return self.intern_raw(TAG_DIV, 0, c_id.0, ub.0, 0, 0);
            }
            return self.intern_raw(TAG_DIV, 0, a.0, b.0, 0, 0);
        };
        if let Some(cb) = self.const_value(b) {
            return self.scale_base(ca / cb, ua);
        }
        let (cb, Some(ub)) = self.split_coeff(b) else {
            return self.intern_raw(TAG_DIV, 0, a.0, b.0, 0, 0);
        };
        let ratio = ca / cb;
        if ua == ub {
            return self.constant(ratio);
        }
        let (base_a, exp_a) = self.base_and_exponent(ua);
        let (base_b, exp_b) = self.base_and_exponent(ub);
        if base_a == base_b
            && let (Some(ea), Some(eb)) = (self.const_value(exp_a), self.const_value(exp_b))
        {
            let diff = ea - eb;
            if diff >= 0.0 {
                let p = self.constant(diff)?;
                let pw = self.pow(base_a, p)?;
                return self.scale_base(ratio, pw);
            }
            let p = self.constant(-diff)?;
            let den = self.pow(base_a, p)?;
            let num = self.constant(ratio)?;
            return self.intern_raw(TAG_DIV, 0, num.0, den.0, 0, 0);
        }
        let num = self.scale_base(ratio, ua)?;
        self.intern_raw(TAG_DIV, 0, num.0, ub.0, 0, 0)
    }

    /// Canonicalizes exponentiation ($x^0 \to 1$, $x^1 \to x$, $1^x \to 1$, $(u^p)^q \to u^{pq}$ for integer $q$).
    pub fn pow(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, SymbolicError> {
        self.check_node(a)?;
        self.check_node(b)?;
        if b == self.zero_id || a == self.one_id {
            return Ok(self.one_id);
        }
        if b == self.one_id {
            return Ok(a);
        }
        if let Some(cb) = self.const_value(b) {
            if a == self.zero_id && cb > 0.0 {
                return Ok(self.zero_id);
            }
            if let Some(ca) = self.const_value(a) {
                let v = libm::pow(ca, cb);
                if v.is_finite() {
                    return self.constant(v);
                }
            }
            if is_exact_integer(cb)
                && let DagOp::Pow(inner, exp1) = self.decode_unchecked(a.index())
            {
                let prod_exp = self.mul(exp1, b)?;
                return self.pow(inner, prod_exp);
            }
        }
        self.intern_raw(TAG_POW, 0, a.0, b.0, 0, 0)
    }

    /// Interns a unary elementary function node, folding finite constant arguments.
    pub fn func1(&mut self, func: DagFunc1, arg: NodeId) -> Result<NodeId, SymbolicError> {
        self.check_node(arg)?;
        if let Some(c) = self.const_value(arg) {
            let v = func.eval_f64(c);
            if v.is_finite() {
                return self.constant(v);
            }
        }
        self.intern_raw(TAG_FUNC1, func as u8, arg.0, 0, 0, 0)
    }

    /// Interns a binary built-in function node, folding finite constant arguments.
    pub fn func2(&mut self, func: DagFunc2, a: NodeId, b: NodeId) -> Result<NodeId, SymbolicError> {
        self.check_node(a)?;
        self.check_node(b)?;
        if let (Some(ca), Some(cb)) = (self.const_value(a), self.const_value(b)) {
            let v = func.eval_f64(ca, cb);
            if v.is_finite() {
                return self.constant(v);
            }
        }
        self.intern_raw(TAG_FUNC2, func as u8, a.0, b.0, 0, 0)
    }

    /// Interns a three-argument `clamp(x, lo, hi)` node, folding finite constant arguments.
    pub fn clamp(&mut self, x: NodeId, lo: NodeId, hi: NodeId) -> Result<NodeId, SymbolicError> {
        self.check_node(x)?;
        self.check_node(lo)?;
        self.check_node(hi)?;
        if let (Some(xv), Some(lv), Some(hv)) = (
            self.const_value(x),
            self.const_value(lo),
            self.const_value(hi),
        ) && lv <= hv
        {
            return self.constant(libm::fmin(libm::fmax(xv, lv), hv));
        }
        self.intern_raw(TAG_CLAMP, 0, x.0, lo.0, hi.0, 0)
    }
}

#[inline]
fn is_exact_integer(val: f64) -> bool {
    val.is_finite() && libm::fabs(val) <= 1_048_576.0 && libm::trunc(val) == val
}
