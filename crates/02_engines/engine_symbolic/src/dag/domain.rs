// [cite:engine_symbolic]
//! Iterative `#![no_std]` real-domain soundness predicates for [`ArenaDag`] algebraic rewrites.

use super::arena_dag::ArenaDag;
use super::node::{DagFunc1, DagFunc2, DagOp, NodeId};

const MAX_DOMAIN_NODES: usize = 64;
const MAX_DOMAIN_STACK: usize = 3 * MAX_DOMAIN_NODES + 1;

const FLAG_TOTAL: u8 = 1 << 0;
const FLAG_NONNEG: u8 = 1 << 1;
const FLAG_POS: u8 = 1 << 2;
const FLAG_NONZERO: u8 = 1 << 3;

#[inline]
pub(super) fn is_exact_integer(val: f64) -> bool {
    val.is_finite() && libm::fabs(val) <= 1_048_576.0 && libm::trunc(val) == val
}

#[inline]
pub(super) fn is_even_integer(val: f64) -> bool {
    is_exact_integer(val) && libm::trunc(val * 0.5) * 2.0 == val
}

impl<'a> ArenaDag<'a> {
    /// Returns `true` when `id` is provably finite and real-valued for all finite real inputs.
    #[inline]
    pub(super) fn is_total_real(&self, id: NodeId) -> bool {
        (self.domain_flags(id) & FLAG_TOTAL) != 0
    }

    /// Returns `true` when `id` is provably total real and $\ge 0$ for all finite real inputs.
    #[inline]
    pub(super) fn is_definitely_nonnegative(&self, id: NodeId) -> bool {
        (self.domain_flags(id) & FLAG_NONNEG) != 0
    }

    /// Returns `true` when `id` is provably total real and $> 0$ for all finite real inputs.
    #[inline]
    pub(super) fn is_definitely_positive(&self, id: NodeId) -> bool {
        (self.domain_flags(id) & FLAG_POS) != 0
    }

    /// Returns `true` when `id` is provably total real and $\ne 0$ for all finite real inputs.
    #[inline]
    pub(super) fn is_definitely_nonzero(&self, id: NodeId) -> bool {
        (self.domain_flags(id) & FLAG_NONZERO) != 0
    }

    fn domain_flags(&self, root: NodeId) -> u8 {
        if root.index() >= self.len {
            return 0;
        }
        let mut cache = [(u32::MAX, 0_u8); MAX_DOMAIN_NODES];
        let mut cache_len = 0usize;
        let mut stack = [(NodeId::INVALID, false); MAX_DOMAIN_STACK];
        stack[0] = (root, false);
        let mut sp = 1usize;

        while sp > 0 {
            sp -= 1;
            let (id, ready) = stack[sp];
            if lookup_flag(&cache[..cache_len], id.0).is_some() {
                continue;
            }
            if !ready {
                if sp + 4 > MAX_DOMAIN_STACK || cache_len >= MAX_DOMAIN_NODES {
                    return 0;
                }
                stack[sp] = (id, true);
                sp += 1;
                for child in self.domain_children(id).into_iter().flatten() {
                    if lookup_flag(&cache[..cache_len], child.0).is_none() {
                        stack[sp] = (child, false);
                        sp += 1;
                    }
                }
            } else {
                if cache_len >= MAX_DOMAIN_NODES {
                    return 0;
                }
                let f = self.eval_node_flags(id, &cache[..cache_len]);
                cache[cache_len] = (id.0, f);
                cache_len += 1;
            }
        }
        lookup_flag(&cache[..cache_len], root.0).unwrap_or(0)
    }

    fn domain_children(&self, id: NodeId) -> [Option<NodeId>; 3] {
        match self.decode_unchecked(id.index()) {
            DagOp::Const(_) | DagOp::Var(_) | DagOp::ImagUnit => [None, None, None],
            DagOp::Neg(a) | DagOp::Func1(_, a) => [Some(a), None, None],
            DagOp::Clamp(x, lo, hi) => [Some(x), Some(lo), Some(hi)],
            DagOp::Add(a, b)
            | DagOp::Sub(a, b)
            | DagOp::Mul(a, b)
            | DagOp::Div(a, b)
            | DagOp::Pow(a, b)
            | DagOp::Func2(_, a, b) => [Some(a), Some(b), None],
        }
    }

    fn eval_node_flags(&self, id: NodeId, cache: &[(u32, u8)]) -> u8 {
        let get = |cid: NodeId| lookup_flag(cache, cid.0).unwrap_or(0);
        match self.decode_unchecked(id.index()) {
            DagOp::Const(c) => const_flags(c),
            DagOp::Var(_) => FLAG_TOTAL,
            DagOp::ImagUnit => 0,
            DagOp::Neg(a) => {
                let fa = get(a);
                if (fa & FLAG_TOTAL) == 0 {
                    0
                } else {
                    FLAG_TOTAL | (fa & FLAG_NONZERO)
                }
            }
            DagOp::Add(a, b) => add_flags(get(a), get(b)),
            DagOp::Sub(a, b) => {
                if (get(a) & get(b) & FLAG_TOTAL) != 0 {
                    FLAG_TOTAL
                } else {
                    0
                }
            }
            DagOp::Mul(a, b) => mul_flags(get(a), get(b)),
            DagOp::Div(a, b) => div_flags(get(a), get(b)),
            DagOp::Pow(a, b) => pow_flags(get(a), get(b), self.const_value(b)),
            DagOp::Func1(func, a) => func1_flags(func, get(a)),
            DagOp::Func2(func, a, b) => func2_flags(func, get(a), get(b)),
            DagOp::Clamp(x, lo, hi) => clamp_flags(
                get(x),
                get(lo),
                get(hi),
                self.const_value(lo),
                self.const_value(hi),
            ),
        }
    }
}

#[inline]
fn lookup_flag(cache: &[(u32, u8)], key: u32) -> Option<u8> {
    for &(k, v) in cache {
        if k == key {
            return Some(v);
        }
    }
    None
}

#[inline]
fn const_flags(c: f64) -> u8 {
    if !c.is_finite() {
        return 0;
    }
    let mut f = FLAG_TOTAL;
    if c >= 0.0 {
        f |= FLAG_NONNEG;
    }
    if c > 0.0 {
        f |= FLAG_POS;
    }
    if c != 0.0 {
        f |= FLAG_NONZERO;
    }
    f
}

#[inline]
const fn add_flags(fa: u8, fb: u8) -> u8 {
    if (fa & fb & FLAG_TOTAL) == 0 {
        return 0;
    }
    let mut f = FLAG_TOTAL;
    if (fa & FLAG_NONNEG) != 0 && (fb & FLAG_NONNEG) != 0 {
        f |= FLAG_NONNEG;
        if (fa & FLAG_POS) != 0 || (fb & FLAG_POS) != 0 {
            f |= FLAG_POS | FLAG_NONZERO;
        }
    }
    f
}

#[inline]
const fn mul_flags(fa: u8, fb: u8) -> u8 {
    if (fa & fb & FLAG_TOTAL) == 0 {
        return 0;
    }
    let mut f = FLAG_TOTAL;
    if (fa & FLAG_NONNEG) != 0 && (fb & FLAG_NONNEG) != 0 {
        f |= FLAG_NONNEG;
    }
    if (fa & FLAG_POS) != 0 && (fb & FLAG_POS) != 0 {
        f |= FLAG_POS | FLAG_NONZERO;
    }
    if (fa & FLAG_NONZERO) != 0 && (fb & FLAG_NONZERO) != 0 {
        f |= FLAG_NONZERO;
    }
    f
}

#[inline]
const fn div_flags(fa: u8, fb: u8) -> u8 {
    if (fa & FLAG_TOTAL) == 0 || (fb & FLAG_NONZERO) == 0 {
        return 0;
    }
    let mut f = FLAG_TOTAL;
    if (fa & FLAG_NONNEG) != 0 && (fb & FLAG_POS) != 0 {
        f |= FLAG_NONNEG;
    }
    if (fa & FLAG_POS) != 0 && (fb & FLAG_POS) != 0 {
        f |= FLAG_POS | FLAG_NONZERO;
    }
    if (fa & FLAG_NONZERO) != 0 {
        f |= FLAG_NONZERO;
    }
    f
}

fn pow_flags(fa: u8, fb: u8, cb: Option<f64>) -> u8 {
    if (fa & fb & FLAG_TOTAL) == 0 {
        return 0;
    }
    if (fa & FLAG_POS) != 0 {
        return FLAG_TOTAL | FLAG_NONNEG | FLAG_POS | FLAG_NONZERO;
    }
    if let Some(e) = cb {
        if is_exact_integer(e) {
            if e == 0.0 {
                return FLAG_TOTAL | FLAG_NONNEG | FLAG_POS | FLAG_NONZERO;
            }
            if e > 0.0 {
                let mut f = FLAG_TOTAL;
                if is_even_integer(e) || (fa & FLAG_NONNEG) != 0 {
                    f |= FLAG_NONNEG;
                }
                if (fa & FLAG_NONZERO) != 0 {
                    f |= FLAG_NONZERO;
                    if is_even_integer(e) {
                        f |= FLAG_POS;
                    }
                }
                return f;
            }
            if (fa & FLAG_NONZERO) != 0 {
                let mut f = FLAG_TOTAL | FLAG_NONZERO;
                if is_even_integer(e) {
                    f |= FLAG_NONNEG | FLAG_POS;
                }
                return f;
            }
            return 0;
        }
        if (fa & FLAG_NONNEG) != 0 && e > 0.0 {
            return FLAG_TOTAL | FLAG_NONNEG;
        }
        return 0;
    }
    if (fa & FLAG_NONNEG) != 0 && (fb & FLAG_POS) != 0 {
        FLAG_TOTAL | FLAG_NONNEG
    } else {
        0
    }
}

#[inline]
const fn func1_flags(func: DagFunc1, fa: u8) -> u8 {
    if (fa & FLAG_TOTAL) == 0 {
        return 0;
    }
    match func {
        DagFunc1::Sin | DagFunc1::Cos | DagFunc1::Sinh | DagFunc1::Tanh | DagFunc1::Atan => {
            FLAG_TOTAL
        }
        DagFunc1::Exp | DagFunc1::Cosh => FLAG_TOTAL | FLAG_NONNEG | FLAG_POS | FLAG_NONZERO,
        DagFunc1::Abs | DagFunc1::Step | DagFunc1::Rect => FLAG_TOTAL | FLAG_NONNEG,
        DagFunc1::Sqrt => {
            if (fa & FLAG_POS) != 0 {
                FLAG_TOTAL | FLAG_NONNEG | FLAG_POS | FLAG_NONZERO
            } else if (fa & FLAG_NONNEG) != 0 {
                FLAG_TOTAL | FLAG_NONNEG
            } else {
                0
            }
        }
        DagFunc1::Ln | DagFunc1::Log10 => {
            if (fa & FLAG_POS) != 0 {
                FLAG_TOTAL
            } else {
                0
            }
        }
        DagFunc1::Tan | DagFunc1::Asin | DagFunc1::Acos => 0,
    }
}

#[inline]
const fn func2_flags(func: DagFunc2, fa: u8, fb: u8) -> u8 {
    if (fa & fb & FLAG_TOTAL) == 0 {
        return 0;
    }
    match func {
        DagFunc2::Min | DagFunc2::Max => {
            FLAG_TOTAL | ((fa & fb) & (FLAG_NONNEG | FLAG_POS | FLAG_NONZERO))
        }
        DagFunc2::Atan2 => FLAG_TOTAL,
    }
}

#[inline]
fn clamp_flags(fx: u8, flo: u8, fhi: u8, lv: Option<f64>, hv: Option<f64>) -> u8 {
    if (fx & flo & fhi & FLAG_TOTAL) == 0 {
        return 0;
    }
    if let (Some(lo), Some(hi)) = (lv, hv)
        && lo <= hi
    {
        let mut f = FLAG_TOTAL;
        if lo >= 0.0 {
            f |= FLAG_NONNEG;
        }
        if lo > 0.0 {
            f |= FLAG_POS | FLAG_NONZERO;
        }
        return f;
    }
    0
}
