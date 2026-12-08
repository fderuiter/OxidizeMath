// [cite:engine_symbolic]
//! Division, exponentiation, power-coalescing, and elementary function canonicalization for [`ArenaDag`].

use super::arena_dag::ArenaDag;
use super::domain::is_exact_integer;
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
        self.sort_factors_by_base(&mut combined[..total]);
        total = self.coalesce_powers(&mut combined, total)?;
        self.build_scaled_product(coeff, &combined[..total])
    }

    fn sort_factors_by_base(&self, slice: &mut [NodeId]) {
        for i in 1..slice.len() {
            let key = slice[i];
            let key_pair = self.base_and_exponent(key);
            let mut j = i;
            while j > 0 && self.base_and_exponent(slice[j - 1]) > key_pair {
                slice[j] = slice[j - 1];
                j -= 1;
            }
            slice[j] = key;
        }
    }

    fn can_merge_powers(&self, base: NodeId, exp_a: NodeId, exp_b: NodeId) -> bool {
        if self.is_definitely_positive(base) {
            return true;
        }
        let (Some(ea), Some(eb)) = (self.const_value(exp_a), self.const_value(exp_b)) else {
            return false;
        };
        if self.is_definitely_nonnegative(base) && ea > 0.0 && eb > 0.0 {
            return true;
        }
        if self.is_definitely_nonzero(base) && is_exact_integer(ea) && is_exact_integer(eb) {
            return true;
        }
        self.is_total_real(base)
            && is_exact_integer(ea)
            && is_exact_integer(eb)
            && ea > 0.0
            && eb > 0.0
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
            let (base_i, mut acc_exp) = self.base_and_exponent(factors[idx]);
            let mut merged_any = false;
            let mut next = idx + 1;
            while next < len {
                let (base_j, exp_j) = self.base_and_exponent(factors[next]);
                if base_j != base_i || !self.can_merge_powers(base_i, acc_exp, exp_j) {
                    break;
                }
                acc_exp = self.add(acc_exp, exp_j)?;
                merged_any = true;
                next += 1;
            }
            let merged = if merged_any {
                self.pow(base_i, acc_exp)?
            } else {
                factors[idx]
            };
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

    /// Canonicalizes division ($0 / x \to 0$, $x / 1 \to x$, $x / x \to 1$ on non-zero domains, shared-base cancellation).
    pub fn div(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, SymbolicError> {
        self.check_node(a)?;
        self.check_node(b)?;
        if self.const_value(b) == Some(0.0) {
            return Err(SymbolicError::DivisionByZero);
        }
        if a == self.zero_id && self.is_definitely_nonzero(b) {
            return Ok(self.zero_id);
        }
        if b == self.one_id {
            return Ok(a);
        }
        if a == b && self.is_definitely_nonzero(a) {
            return Ok(self.one_id);
        }
        if let (Some(ca), Some(cb)) = (self.const_value(a), self.const_value(b)) {
            return self.constant(ca / cb);
        }
        if let DagOp::Div(na, da) = self.decode_unchecked(a.index()) {
            let den = self.mul(da, b)?;
            return self.div(na, den);
        }
        if let DagOp::Div(nb, db) = self.decode_unchecked(b.index())
            && self.is_definitely_nonzero(db)
        {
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
        if ua == ub && self.is_definitely_nonzero(ua) {
            return self.constant(ratio);
        }
        self.cancel_product_fraction(ratio, ua, ub)
    }

    fn cancel_product_fraction(
        &mut self,
        ratio: f64,
        ua: NodeId,
        ub: NodeId,
    ) -> Result<NodeId, SymbolicError> {
        let (fa, na) = self.collect_unit_factors(ua);
        let (mut fb, nb) = self.collect_unit_factors(ub);
        let mut used_b = [false; MAX_PRODUCT_FACTORS];
        let mut rem_num = [NodeId::INVALID; MAX_PRODUCT_FACTORS];
        let mut n_num = 0usize;

        for &fac_a in &fa[..na] {
            if let Some(leftover) =
                self.cancel_factor_against_den(fac_a, &mut fb[..nb], &mut used_b)?
            {
                rem_num[n_num] = leftover;
                n_num += 1;
            }
        }
        let mut rem_den = [NodeId::INVALID; MAX_PRODUCT_FACTORS];
        let mut n_den = 0usize;
        for j in 0..nb {
            if !used_b[j] {
                rem_den[n_den] = fb[j];
                n_den += 1;
            }
        }
        sort_node_slice(&mut rem_num[..n_num]);
        sort_node_slice(&mut rem_den[..n_den]);
        if n_den == 0 {
            return self.build_scaled_product(ratio, &rem_num[..n_num]);
        }
        let num = self.build_scaled_product(ratio, &rem_num[..n_num])?;
        let den = self.build_sorted_product(&rem_den[..n_den])?;
        self.intern_raw(TAG_DIV, 0, num.0, den.0, 0, 0)
    }

    fn cancel_factor_against_den(
        &mut self,
        fac_a: NodeId,
        fb: &mut [NodeId],
        used_b: &mut [bool],
    ) -> Result<Option<NodeId>, SymbolicError> {
        let (base_a, exp_a) = self.base_and_exponent(fac_a);
        if !self.is_definitely_nonzero(fac_a) {
            return Ok(Some(fac_a));
        }
        for j in 0..fb.len() {
            if used_b[j] || !self.is_definitely_nonzero(fb[j]) {
                continue;
            }
            let (base_b, exp_b) = self.base_and_exponent(fb[j]);
            if base_a != base_b {
                continue;
            }
            if exp_a == exp_b {
                used_b[j] = true;
                return Ok(None);
            }
            if let (Some(ea), Some(eb)) = (self.const_value(exp_a), self.const_value(exp_b)) {
                let diff = ea - eb;
                if diff > 0.0 {
                    used_b[j] = true;
                    let p = self.constant(diff)?;
                    return self.pow(base_a, p).map(Some);
                }
                if diff < 0.0 {
                    let p = self.constant(-diff)?;
                    fb[j] = self.pow(base_a, p)?;
                    return Ok(None);
                }
                used_b[j] = true;
                return Ok(None);
            }
        }
        Ok(Some(fac_a))
    }

    fn can_fold_nested_pow(&self, inner: NodeId, exp1: NodeId, q: f64) -> bool {
        if !is_exact_integer(q) {
            return false;
        }
        if self.is_definitely_positive(inner) {
            return true;
        }
        let Some(p) = self.const_value(exp1) else {
            return false;
        };
        if self.is_definitely_nonnegative(inner) && p > 0.0 && q > 0.0 {
            return true;
        }
        if self.is_definitely_nonzero(inner) && is_exact_integer(p) {
            return true;
        }
        self.is_total_real(inner) && is_exact_integer(p) && p > 0.0 && q > 0.0
    }

    /// Canonicalizes exponentiation ($x^0 \to 1$, $x^1 \to x$, $1^x \to 1$, $(u^p)^q \to u^{pq}$ under real-domain guards).
    pub fn pow(&mut self, a: NodeId, b: NodeId) -> Result<NodeId, SymbolicError> {
        self.check_node(a)?;
        self.check_node(b)?;
        if b == self.zero_id && self.is_total_real(a) {
            return Ok(self.one_id);
        }
        if a == self.one_id && self.is_total_real(b) {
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
            if let DagOp::Pow(inner, exp1) = self.decode_unchecked(a.index())
                && self.can_fold_nested_pow(inner, exp1, cb)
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
