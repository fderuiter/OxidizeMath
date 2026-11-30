// [cite:math_scalars]
//! Error-free Dekker/Knuth floating-point transformations, rescaled `diff_of_products`, and subnormal `isqrt` hypotenuse.

#[inline]
pub(crate) fn veltkamp_split(a: f64) -> (f64, f64) {
    const FACTOR: f64 = 134_217_729.0; // 2^27 + 1
    let c = FACTOR * a;
    let hi = c - (c - a);
    (hi, a - hi)
}

#[inline]
pub(crate) fn dekker_two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (a_hi, a_lo) = veltkamp_split(a);
    let (b_hi, b_lo) = veltkamp_split(b);
    let err = (((a_hi * b_hi - p) + a_hi * b_lo) + a_lo * b_hi) + a_lo * b_lo;
    (p, err)
}

#[inline]
pub(crate) fn dekker_two_sq(a: f64) -> (f64, f64) {
    let p = a * a;
    let (hi, lo) = veltkamp_split(a);
    let err = ((hi * hi - p) + 2.0 * hi * lo) + lo * lo;
    (p, err)
}

#[inline]
pub(crate) fn knuth_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let a_prime = s - b;
    let b_prime = s - a_prime;
    let da = a - a_prime;
    let db = b - b_prime;
    (s, da + db)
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
