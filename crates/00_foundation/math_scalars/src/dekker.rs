// [cite:math_scalars]
//! Error-free Dekker/Knuth floating-point transformations, rescaled `diff_of_products`, and subnormal `isqrt` hypotenuse.

#[inline(always)]
pub(crate) fn veltkamp_split(a: f64) -> (f64, f64) {
    const FACTOR: f64 = 134_217_729.0; // 2^27 + 1
    let c = FACTOR * a;
    let hi = c - (c - a);
    (hi, a - hi)
}

#[inline(always)]
pub(crate) fn dekker_two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (a_hi, a_lo) = veltkamp_split(a);
    let (b_hi, b_lo) = veltkamp_split(b);
    let err = (((a_hi * b_hi - p) + a_hi * b_lo) + a_lo * b_hi) + a_lo * b_lo;
    (p, err)
}

#[inline(always)]
pub(crate) fn dekker_two_sq(a: f64) -> (f64, f64) {
    let p = a * a;
    let (hi, lo) = veltkamp_split(a);
    let err = ((hi * hi - p) + 2.0 * hi * lo) + lo * lo;
    (p, err)
}

#[inline(always)]
pub(crate) fn knuth_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    if !s.is_finite() {
        return (s, if s.is_nan() { f64::NAN } else { 0.0 });
    }
    let a_prime = s - b;
    let b_prime = s - a_prime;
    let da = a - a_prime;
    let db = b - b_prime;
    (s, da + db)
}

#[inline(always)]
pub(crate) fn fast_two_sum_f64(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    if !s.is_finite() {
        return (s, if s.is_nan() { f64::NAN } else { 0.0 });
    }
    (s, b - (s - a))
}

#[inline(always)]
pub(crate) fn two_prod_f64(a: f64, b: f64) -> (f64, f64) {
    const SPLIT_MIN: f64 = f64::from_bits(0x0370_0000_0000_0000); // 2^-968
    const SPLIT_MAX: f64 = f64::from_bits(0x7e20_0000_0000_0000); // 2^995
    const PROD_MIN: f64 = f64::from_bits(0x0390_0000_0000_0000); // 2^-966
    let p = a * b;
    let aa = a.abs();
    let bb = b.abs();
    if (SPLIT_MIN..=SPLIT_MAX).contains(&aa)
        && (SPLIT_MIN..=SPLIT_MAX).contains(&bb)
        && p.abs() >= PROD_MIN
    {
        return dekker_two_prod(a, b);
    }
    two_prod_f64_rescaled(a, b, p)
}

#[cold]
fn two_prod_f64_rescaled(a: f64, b: f64, p: f64) -> (f64, f64) {
    if !p.is_finite() {
        return (p, if p.is_nan() { f64::NAN } else { 0.0 });
    }
    if a == 0.0 || b == 0.0 {
        return (p, 0.0);
    }
    let ea = libm::ilogb(a);
    let eb = libm::ilogb(b);
    let e_sum = ea + eb;
    let (p_s, e_s) = dekker_two_prod(libm::scalbn(a, -ea), libm::scalbn(b, -eb));
    if p.abs() >= f64::MIN_POSITIVE {
        (p, libm::scalbn(e_s, e_sum))
    } else {
        let p_up = libm::scalbn(p, -e_sum);
        (p, libm::scalbn((p_s - p_up) + e_s, e_sum))
    }
}

#[inline(always)]
pub(crate) fn two_sq_f64(a: f64) -> (f64, f64) {
    const SQ_MIN: f64 = f64::from_bits(0x21c0_0000_0000_0000); // 2^-483
    const SQ_MAX: f64 = f64::from_bits(0x5fe0_0000_0000_0000); // 2^511
    let aa = a.abs();
    if (SQ_MIN..=SQ_MAX).contains(&aa) {
        return dekker_two_sq(a);
    }
    two_sq_f64_rescaled(a)
}

#[cold]
fn two_sq_f64_rescaled(a: f64) -> (f64, f64) {
    let p = a * a;
    if !p.is_finite() {
        return (p, if p.is_nan() { f64::NAN } else { 0.0 });
    }
    if a == 0.0 {
        return (p, 0.0);
    }
    let ea = libm::ilogb(a);
    let e_sum = 2 * ea;
    let (p_s, e_s) = dekker_two_sq(libm::scalbn(a, -ea));
    if p >= f64::MIN_POSITIVE {
        (p, libm::scalbn(e_s, e_sum))
    } else {
        let p_up = libm::scalbn(p, -e_sum);
        (p, libm::scalbn((p_s - p_up) + e_s, e_sum))
    }
}

#[inline(always)]
pub(crate) fn two_prod_f32(a: f32, b: f32) -> (f32, f32) {
    let p = a * b;
    if !p.is_finite() {
        return (p, if p.is_nan() { f32::NAN } else { 0.0 });
    }
    if a == 0.0 || b == 0.0 {
        return (p, 0.0);
    }
    let exact = f64::from(a) * f64::from(b);
    (p, (exact - f64::from(p)) as f32)
}

#[inline(always)]
pub(crate) fn two_sq_f32(a: f32) -> (f32, f32) {
    two_prod_f32(a, a)
}

#[inline]
pub(crate) fn hypot_subnormal_f64(hi: f64, lo: f64) -> f64 {
    let m_hi = u128::from(hi.to_bits());
    let m_lo = u128::from(lo.to_bits());
    let sum_sq = m_hi * m_hi + m_lo * m_lo;
    let root = sum_sq.isqrt();
    let rem = sum_sq - root * root;
    let rounded = if rem > root { root + 1 } else { root };
    f64::from_bits(rounded as u64)
}

#[inline]
pub(crate) fn diff_of_products_f64(a: f64, b: f64, c: f64, d: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() || !d.is_finite() {
        return a * b - c * d;
    }
    if a == 0.0 || b == 0.0 || c == 0.0 || d == 0.0 {
        return a * b - c * d;
    }
    let ea = libm::ilogb(a);
    let eb = libm::ilogb(b);
    let ec = libm::ilogb(c);
    let ed = libm::ilogb(d);
    let (p1, e1) = dekker_two_prod(libm::scalbn(a, -ea), libm::scalbn(b, -eb));
    let (p2, e2) = dekker_two_prod(libm::scalbn(c, -ec), libm::scalbn(d, -ed));
    let eab = ea + eb;
    let ecd = ec + ed;
    let (e_max, q1, r1, q2, r2) = if eab >= ecd {
        let shift = (ecd - eab).max(-900);
        (
            eab,
            p1,
            e1,
            libm::scalbn(p2, shift),
            libm::scalbn(e2, shift),
        )
    } else {
        let shift = (eab - ecd).max(-900);
        (
            ecd,
            libm::scalbn(p1, shift),
            libm::scalbn(e1, shift),
            p2,
            e2,
        )
    };
    let (s0, s0_err) = knuth_two_sum(q1, -q2);
    let err = s0_err + (r1 - r2);
    let (res, res_err) = knuth_two_sum(s0, err);
    if res == 0.0 {
        return 0.0;
    }
    let adj = if libm::ilogb(res) + e_max < -1022 && res_err != 0.0 && (res.to_bits() & 1) == 0 {
        if (res > 0.0) == (res_err > 0.0) {
            res.next_up()
        } else {
            res.next_down()
        }
    } else {
        res
    };
    libm::scalbn(adj, e_max)
}

#[inline]
pub(crate) fn diff_of_products_f32(a: f32, b: f32, c: f32, d: f32) -> f32 {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() || !d.is_finite() {
        return a * b - c * d;
    }
    let ab = f64::from(a) * f64::from(b);
    let cd = f64::from(c) * f64::from(d);
    let (s, err) = knuth_two_sum(ab, -cd);
    let adj = if s != 0.0 && err != 0.0 && (s.to_bits() & 1) == 0 {
        if (s > 0.0) == (err > 0.0) {
            s.next_up()
        } else {
            s.next_down()
        }
    } else {
        s
    };
    adj as f32
}

#[inline(always)]
pub(crate) fn neumaier_push_f64(sum: &mut f64, comp: &mut f64, value: f64) {
    let t = *sum + value;
    if !t.is_finite() {
        *sum = t;
        *comp = if t.is_nan() { f64::NAN } else { 0.0 };
        return;
    }
    if f64::abs(*sum) >= f64::abs(value) {
        *comp += (*sum - t) + value;
    } else {
        *comp += (value - t) + *sum;
    }
    *sum = t;
}

#[inline(always)]
pub(crate) fn neumaier_push_f32(sum: &mut f32, comp: &mut f32, value: f32) {
    let t = *sum + value;
    if !t.is_finite() {
        *sum = t;
        *comp = if t.is_nan() { f32::NAN } else { 0.0 };
        return;
    }
    if f32::abs(*sum) >= f32::abs(value) {
        *comp += (*sum - t) + value;
    } else {
        *comp += (value - t) + *sum;
    }
    *sum = t;
}

#[inline(always)]
pub(crate) fn dot2_push_fast_f64(
    sum: &mut f64,
    comp: &mut f64,
    scale_exp: i32,
    a: f64,
    b: f64,
) -> bool {
    const BOUND: f64 = f64::from_bits(0x5df0_0000_0000_0000); // 2^480
    const FLOOR: f64 = f64::from_bits(0x21f0_0000_0000_0000); // 2^-480
    const SUM_CAP: f64 = f64::from_bits(0x7dd0_0000_0000_0000); // 2^990
    if scale_exp != 0 {
        return false;
    }
    if (f64::abs(a) <= BOUND) & (f64::abs(b) <= BOUND) & (f64::abs(*sum) <= SUM_CAP) {
        if (a == 0.0) | (b == 0.0) {
            return true;
        }
        let p = a * b;
        if f64::abs(p) >= FLOOR {
            const FACTOR: f64 = 134_217_729.0; // 2^27 + 1
            let ca = FACTOR * a;
            let a_hi = ca - (ca - a);
            let a_lo = a - a_hi;
            let cb = FACTOR * b;
            let b_hi = cb - (cb - b);
            let b_lo = b - b_hi;
            let r = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
            let s = *sum + p;
            let ap = s - p;
            let bp = s - ap;
            *comp += ((*sum - ap) + (p - bp)) + r;
            *sum = s;
            return true;
        }
    }
    false
}

#[inline(always)]
pub(crate) fn dot2_push_fast_f32(
    sum: &mut f32,
    comp: &mut f32,
    scale_exp: i32,
    a: f32,
    b: f32,
) -> bool {
    const BOUND: f32 = f32::from_bits(0x5780_0000); // 2^48
    const FLOOR: f32 = f32::from_bits(0x2780_0000); // 2^-48
    const SUM_CAP: f32 = f32::from_bits(0x7180_0000); // 2^100
    if scale_exp != 0 {
        return false;
    }
    if (f32::abs(a) <= BOUND) & (f32::abs(b) <= BOUND) & (f32::abs(*sum) <= SUM_CAP) {
        if (a == 0.0) | (b == 0.0) {
            return true;
        }
        let p = a * b;
        if f32::abs(p) >= FLOOR {
            let exact = f64::from(a) * f64::from(b);
            let r = (exact - f64::from(p)) as f32;
            let s = *sum + p;
            let ap = s - p;
            let bp = s - ap;
            *comp += ((*sum - ap) + (p - bp)) + r;
            *sum = s;
            return true;
        }
    }
    false
}
