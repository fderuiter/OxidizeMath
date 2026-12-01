// [cite:hurwitz_kronecker]
// [cite:modular_polynomials_review]
//! Shared zero-allocation real discriminant/slope kernels and $\mathbb{F}_p$ singular helpers.

use super::{FpSingularCubic, SingularityKind};
use crate::pure_math::elliptic_curves::EllipticCurveError;
use crate::pure_math::elliptic_curves::modular_fp::{
    ChordStepFp, mod_inv_fp, mod_mul, mod_reduce, shortest_torus_direction, tonelli_shanks_fp,
};
use crate::pure_math::elliptic_curves::weierstrass::{
    AffinePointFp, CurvePoint, MAX_LATTICE_PRIME,
};

#[inline]
#[verified_engine::verified]
pub(in crate::pure_math::elliptic_curves) fn scale_pow2(mut x: f64, mut shift: i32) -> f64 {
    while shift > 1023 {
        x *= f64::from_bits(2046_u64 << 52);
        shift -= 1023;
    }
    while shift < -1022 {
        x *= f64::from_bits(1_u64 << 52);
        shift += 1022;
    }
    x * f64::from_bits(((1023 + shift) as u64) << 52)
}

#[inline]
#[verified_engine::verified]
fn unbiased_exp2(x: f64) -> i32 {
    let ax = x.abs();
    if ax >= f64::MIN_POSITIVE {
        (((ax.to_bits() >> 52) & 0x7ff) as i32) - 1023
    } else {
        let norm = ax * f64::from_bits((1023 + 54) << 52);
        (((norm.to_bits() >> 52) & 0x7ff) as i32) - 1023 - 54
    }
}

/// Evaluates dyadically rescaled, `mul_add`-compensated $4a^3 + 27b^2$, returning
/// `(disc_core_scaled, max_term_scaled, a_scaled, b_scaled, k)` where $(a_s, b_s) = (2^{-2k}a, 2^{-3k}b)$.
#[verified_engine::verified]
pub(in crate::pure_math::elliptic_curves) fn compensated_discriminant_scaled(
    a: f64,
    b: f64,
) -> Option<(f64, f64, f64, f64, i32)> {
    if !a.is_finite() || !b.is_finite() {
        return None;
    }
    if a == 0.0 && b == 0.0 {
        return Some((0.0, 0.0, 0.0, 0.0, 0));
    }
    let ka = if a != 0.0 {
        unbiased_exp2(a).div_euclid(2)
    } else {
        i32::MIN
    };
    let kb = if b != 0.0 {
        unbiased_exp2(b).div_euclid(3)
    } else {
        i32::MIN
    };
    let k_cand = ka.max(kb);
    let k = if k_cand.abs() > 150 { k_cand } else { 0 };
    let a_s = if k == 0 { a } else { scale_pow2(a, -2 * k) };
    let b_s = if k == 0 { b } else { scale_pow2(b, -3 * k) };

    let a2 = a_s * a_s;
    let err_a2 = a_s.mul_add(a_s, -a2);
    let four_a = 4.0 * a_s;
    let term_a = four_a * a2;
    let err_ta = four_a.mul_add(a2, -term_a) + four_a * err_a2;

    let b2 = b_s * b_s;
    let err_b2 = b_s.mul_add(b_s, -b2);
    let term_b = 27.0 * b2;
    let err_tb = 27.0_f64.mul_add(b2, -term_b) + 27.0 * err_b2;

    let sum = term_a + term_b;
    let v = sum - term_a;
    let err_sum = (term_a - (sum - v)) + (term_b - v);
    let disc_core = sum + (err_sum + err_ta + err_tb);
    let scale = term_a.abs().max(term_b);
    Some((disc_core, scale, a_s, b_s, k))
}

#[inline]
#[verified_engine::verified]
fn tangent_slope_at(a: f64, x1: f64, y1: f64) -> f64 {
    let two_y = 2.0 * y1;
    let x1_sq = x1 * x1;
    let num = 3.0_f64.mul_add(x1_sq, a);
    if two_y.is_finite() && num.is_finite() {
        num / two_y
    } else {
        1.5 * x1 * (x1 / y1) + 0.5 * (a / y1)
    }
}

/// Computes the scaled real secant or tangent slope on $y^2 = x^3 + ax + b$.
#[verified_engine::verified]
pub(in crate::pure_math::elliptic_curves) fn real_secant_or_tangent_slope(
    a: f64,
    x1: f64,
    y1: f64,
    x2: f64,
    y2: f64,
) -> Option<f64> {
    if !a.is_finite() || !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite() {
        return None;
    }
    let dx = x2 - x1;
    let x_tol = 64.0 * f64::EPSILON * x1.abs().max(x2.abs());
    if dx.abs() <= x_tol {
        if y1 == 0.0 && y2 == 0.0 {
            return None;
        }
        let opposite_y = (y1 > 0.0 && y2 < 0.0) || (y1 < 0.0 && y2 > 0.0);
        let y_tol = 64.0 * f64::EPSILON * y1.abs().max(y2.abs());
        if opposite_y && (dx == 0.0 || (y1 + y2).abs() <= y_tol) {
            return None;
        }
        let same_sign_y = (y1 > 0.0 && y2 > 0.0) || (y1 < 0.0 && y2 < 0.0);
        if same_sign_y && (y1 - y2).abs() <= y_tol {
            let slope = tangent_slope_at(a, x1, y1);
            return slope.is_finite().then_some(slope);
        }
        if dx == 0.0 {
            return None;
        }
    }
    let dy = y2 - y1;
    let slope = if dy.is_finite() {
        dy / dx
    } else {
        (y2 / dx) - (y1 / dx)
    };
    slope.is_finite().then_some(slope)
}

#[verified_engine::verified]
pub(super) fn scan_affine_points<T>(
    cubic: &FpSingularCubic,
    start: usize,
    out: &mut [T],
    make: fn(i64, i64) -> T,
) -> Result<usize, EllipticCurveError> {
    let p = cubic.p();
    if p > MAX_LATTICE_PRIME {
        return Err(EllipticCurveError::ModulusExceedsLatticeCap {
            modulus: p,
            max_modulus: MAX_LATTICE_PRIME,
        });
    }
    let mut written = start;
    for x in 0..p {
        let (roots, count) = tonelli_shanks_fp(cubic.rhs_mod_p(x), p);
        for &y in roots.iter().take(count) {
            let len = out.len();
            let slot = out
                .get_mut(written)
                .ok_or(EllipticCurveError::BufferTooSmall {
                    required: written + 1,
                    provided: len,
                })?;
            *slot = make(x, y);
            written += 1;
        }
    }
    Ok(written)
}

#[derive(serde::Deserialize)]
pub(super) struct FpSingularCubicSerde {
    a: i64,
    b: i64,
    p: i64,
    kind: SingularityKind,
    singular_x: i64,
}

impl TryFrom<FpSingularCubicSerde> for FpSingularCubic {
    type Error = &'static str;

    fn try_from(raw: FpSingularCubicSerde) -> Result<Self, Self::Error> {
        let classified = FpSingularCubic::classify(raw.a, raw.b, raw.p)
            .map_err(|_| "invalid prime modulus for FpSingularCubic")?
            .ok_or("coefficients define a non-singular curve over F_p")?;
        if classified.a() != raw.a
            || classified.b() != raw.b
            || classified.kind() != raw.kind
            || classified.singular_x() != raw.singular_x
        {
            return Err("inconsistent canonical metadata on FpSingularCubic");
        }
        Ok(classified)
    }
}

#[verified_engine::verified]
pub(super) fn fp_singular_slope(
    cubic: &FpSingularCubic,
    p1: CurvePoint<i64>,
    p2: CurvePoint<i64>,
) -> Option<i64> {
    if cubic.is_singular_vertex(p1) || cubic.is_singular_vertex(p2) {
        return None;
    }
    let (CurvePoint::Affine { x: x1, y: y1 }, CurvePoint::Affine { x: x2, y: y2 }) = (p1, p2)
    else {
        return None;
    };
    let p = cubic.p();
    let (x1, y1) = (mod_reduce(i128::from(x1), p), mod_reduce(i128::from(y1), p));
    let (x2, y2) = (mod_reduce(i128::from(x2), p), mod_reduce(i128::from(y2), p));
    if x1 == x2 {
        (y1 == y2 && y1 != 0)
            .then(|| {
                mod_reduce(
                    i128::from(mod_mul(3, mod_mul(x1, x1, p), p)) + i128::from(cubic.a()),
                    p,
                )
            })
            .and_then(|n| mod_inv_fp(mod_mul(2, y1, p), p).map(|i| mod_mul(n, i, p)))
    } else {
        let n = mod_reduce(i128::from(y2) - i128::from(y1), p);
        let d = mod_reduce(i128::from(x2) - i128::from(x1), p);
        mod_inv_fp(d, p).map(|i| mod_mul(n, i, p))
    }
}

#[verified_engine::verified]
pub(super) fn fp_singular_add_smooth(
    cubic: &FpSingularCubic,
    p1: CurvePoint<i64>,
    p2: CurvePoint<i64>,
) -> Option<CurvePoint<i64>> {
    if cubic.is_singular_vertex(p1) || cubic.is_singular_vertex(p2) {
        return None;
    }
    match (p1, p2) {
        (CurvePoint::Infinity, other) | (other, CurvePoint::Infinity) => Some(other),
        (CurvePoint::Affine { x: x1, y: y1 }, CurvePoint::Affine { x: x2, y: _ }) => {
            let Some(m) = fp_singular_slope(cubic, p1, p2) else {
                return Some(CurvePoint::Infinity);
            };
            let p = cubic.p();
            let (x1, y1, x2) = (
                mod_reduce(i128::from(x1), p),
                mod_reduce(i128::from(y1), p),
                mod_reduce(i128::from(x2), p),
            );
            let x3 = mod_reduce(
                i128::from(mod_mul(m, m, p)) - i128::from(x1) - i128::from(x2),
                p,
            );
            let dx = mod_reduce(i128::from(x1) - i128::from(x3), p);
            let y3 = mod_reduce(i128::from(mod_mul(m, dx, p)) - i128::from(y1), p);
            Some(CurvePoint::Affine { x: x3, y: y3 })
        }
    }
}

#[verified_engine::verified]
pub(super) fn fp_singular_chord_step(
    cubic: &FpSingularCubic,
    p1: AffinePointFp,
    p2: AffinePointFp,
) -> Option<ChordStepFp> {
    if cubic.is_singular_affine_fp(p1) || cubic.is_singular_affine_fp(p2) {
        return None;
    }
    let (AffinePointFp::Finite { x: x1, y: y1 }, AffinePointFp::Finite { x: x2, y: y2 }) = (p1, p2)
    else {
        return None;
    };
    let p = cubic.p();
    let (x1, y1) = (mod_reduce(i128::from(x1), p), mod_reduce(i128::from(y1), p));
    let (x2, y2) = (mod_reduce(i128::from(x2), p), mod_reduce(i128::from(y2), p));
    let is_tangent = x1 == x2 && y1 == y2;
    let Some(m) = fp_singular_slope(
        cubic,
        CurvePoint::Affine { x: x1, y: y1 },
        CurvePoint::Affine { x: x2, y: y2 },
    ) else {
        return Some(ChordStepFp {
            sum: AffinePointFp::Infinity,
            neg_sum: AffinePointFp::Infinity,
            slope: None,
            geodesic_dir: (0, 1),
            geodesic_span: p,
            is_tangent: false,
        });
    };
    let x3 = mod_reduce(
        i128::from(mod_mul(m, m, p)) - i128::from(x1) - i128::from(x2),
        p,
    );
    let dx13 = mod_reduce(i128::from(x1) - i128::from(x3), p);
    let y3 = mod_reduce(i128::from(mod_mul(m, dx13, p)) - i128::from(y1), p);
    let dir = shortest_torus_direction(m, p);
    let dx31 = mod_reduce(i128::from(x3) - i128::from(x1), p);
    let span = mod_inv_fp(dir.0, p).map_or(0, |inv_u| mod_mul(dx31, inv_u, p));
    Some(ChordStepFp {
        sum: AffinePointFp::Finite { x: x3, y: y3 },
        neg_sum: AffinePointFp::Finite {
            x: x3,
            y: mod_reduce(-i128::from(y3), p),
        },
        slope: Some(m),
        geodesic_dir: dir,
        geodesic_span: span,
        is_tangent,
    })
}
