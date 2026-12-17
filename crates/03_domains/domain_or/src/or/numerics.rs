// [cite:or]
//! Private zero-allocation scale-relative tolerances and overflow-safe geometric roots for `domain_or`.

/// Relative tolerance factor applied to problem magnitude scales.
const REL_EPS: f64 = 1e-12;

/// Computes a scale-relative tolerance `1e-12 * |scale|`, bounded below by `0.0` for zero or non-finite scales.
#[inline]
#[verified_engine::verified]
pub(crate) fn rel_tol(scale: f64) -> f64 {
    let mag = scale.abs();
    if !mag.is_finite() || mag == 0.0 {
        0.0
    } else {
        REL_EPS * mag
    }
}

/// Multiplies three positive finite factors in `(min * max) * mid` order to prevent spurious intermediate overflow/underflow.
#[inline]
#[verified_engine::verified]
fn sorted_mul3(a: f64, b: f64, c: f64) -> f64 {
    let (x, y) = if a <= b { (a, b) } else { (b, a) };
    let (lo, mid, hi) = if c <= x {
        (c, x, y)
    } else if c >= y {
        (x, y, c)
    } else {
        (x, c, y)
    };
    (lo * hi) * mid
}

/// Evaluates $\sqrt{a \cdot b \cdot c}$ for positive finite inputs without intermediate product overflow or underflow.
#[inline]
#[verified_engine::verified]
pub(crate) fn sqrt_product3(a: f64, b: f64, c: f64) -> f64 {
    sorted_mul3(a.sqrt(), b.sqrt(), c.sqrt())
}

/// Evaluates $\sqrt{(a \cdot b) / c}$ for positive finite inputs without intermediate product overflow or underflow.
#[inline]
#[verified_engine::verified]
pub(crate) fn sqrt_ratio2_1(num_a: f64, num_b: f64, den: f64) -> f64 {
    sorted_mul3(num_a.sqrt(), num_b.sqrt(), 1.0 / den.sqrt())
}

/// Evaluates $\sqrt{a / (b \cdot c)}$ for positive finite inputs without intermediate product overflow or underflow.
#[inline]
#[verified_engine::verified]
pub(crate) fn sqrt_ratio1_2(num: f64, den_a: f64, den_b: f64) -> f64 {
    sorted_mul3(num.sqrt(), 1.0 / den_a.sqrt(), 1.0 / den_b.sqrt())
}
