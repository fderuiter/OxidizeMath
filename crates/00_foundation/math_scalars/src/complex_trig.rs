// [cite:math_scalars]
//! Stabilized complex trigonometric and Hull-Fairgrieve-Tang inverse trigonometric kernels.

use crate::complex::{Complex, dyadic_normalize, is_inf, smith_div};
use crate::traits::RealField;

#[inline]
pub(crate) fn goldberg_ln1p<T: RealField>(u: T) -> T {
    let w = T::ONE + u;
    if w <= T::ZERO {
        return if w == T::ZERO {
            T::NEG_INFINITY
        } else {
            T::NAN
        };
    }
    if w == T::ONE {
        u
    } else {
        u * (w.ln() / (w - T::ONE))
    }
}

/// Evaluates $|z|^2 - 1$ without cancellation when $0.75 \le |z|^2 \le 1.5$.
#[inline]
pub(crate) fn unit_circle_rad_sq_minus_one<T: RealField>(ax: T, ay: T) -> T {
    let (hi, lo) = if ax >= ay { (ax, ay) } else { (ay, ax) };
    let s = hi * hi;
    let e_hi = T::diff_of_products(hi, hi, s, T::ONE);
    let t = lo * lo;
    let e_lo = T::diff_of_products(lo, lo, t, T::ONE);
    let (a, b) = if s >= T::HALF {
        (s - T::ONE, t)
    } else {
        (s - T::HALF, t - T::HALF)
    };
    let sum = a + b;
    let sum_err = if a.abs() >= b.abs() {
        (a - sum) + b
    } else {
        (b - sum) + a
    };
    sum + (sum_err + (e_hi + e_lo))
}

#[inline]
fn scaled_trig_prod<T: RealField>(trig: T, hyp_val: T, abs_arg: T, sign_hyp: T) -> T {
    if trig == T::ZERO {
        return T::ZERO.copysign(trig * sign_hyp);
    }
    if hyp_val.is_finite() || !abs_arg.is_finite() {
        return trig * hyp_val;
    }
    let h = (abs_arg * T::HALF).exp();
    if h.is_finite() {
        (T::HALF * h * trig) * h.copysign(sign_hyp)
    } else {
        T::INFINITY.copysign(trig * sign_hyp)
    }
}

#[inline]
pub(crate) fn complex_sin<T: RealField>(z: Complex<T>) -> Complex<T> {
    if z.im == T::ZERO {
        return if z.re.is_finite() {
            Complex::new(z.re.sin(), z.im * z.re.cos())
        } else {
            Complex::new(T::NAN, z.im)
        };
    }
    if z.re == T::ZERO {
        return Complex::new(z.re, z.im.sinh());
    }
    let (sr, cr) = z.re.sin_cos();
    let ay = z.im.abs();
    Complex::new(
        scaled_trig_prod(sr, z.im.cosh(), ay, T::ONE),
        scaled_trig_prod(cr, z.im.sinh(), ay, z.im),
    )
}

#[inline]
pub(crate) fn complex_cos<T: RealField>(z: Complex<T>) -> Complex<T> {
    if z.im == T::ZERO {
        return if z.re.is_finite() {
            Complex::new(z.re.cos(), -z.im * z.re.sin())
        } else {
            Complex::new(T::NAN, T::ZERO)
        };
    }
    if z.re == T::ZERO {
        let im_zero = T::ZERO.copysign(if z.im >= T::ZERO { -z.re } else { z.re });
        return Complex::new(z.im.cosh(), im_zero);
    }
    let (sr, cr) = z.re.sin_cos();
    let ay = z.im.abs();
    Complex::new(
        scaled_trig_prod(cr, z.im.cosh(), ay, T::ONE),
        scaled_trig_prod(-sr, z.im.sinh(), ay, z.im),
    )
}

#[inline]
pub(crate) fn complex_sin_cos<T: RealField>(z: Complex<T>) -> (Complex<T>, Complex<T>) {
    if z.im == T::ZERO || z.re == T::ZERO {
        return (complex_sin(z), complex_cos(z));
    }
    let (sr, cr) = z.re.sin_cos();
    let ay = z.im.abs();
    let sh = z.im.sinh();
    let ch = z.im.cosh();
    let sin_z = Complex::new(
        scaled_trig_prod(sr, ch, ay, T::ONE),
        scaled_trig_prod(cr, sh, ay, z.im),
    );
    let cos_z = Complex::new(
        scaled_trig_prod(cr, ch, ay, T::ONE),
        scaled_trig_prod(-sr, sh, ay, z.im),
    );
    (sin_z, cos_z)
}

#[inline]
pub(crate) fn complex_sinh<T: RealField>(z: Complex<T>) -> Complex<T> {
    if z.im == T::ZERO {
        return Complex::new(z.re.sinh(), z.im);
    }
    if z.re == T::ZERO {
        return if z.im.is_finite() {
            Complex::new(z.re * z.im.cos(), z.im.sin())
        } else {
            Complex::new(z.re, T::NAN)
        };
    }
    let (si, ci) = z.im.sin_cos();
    let ax = z.re.abs();
    Complex::new(
        scaled_trig_prod(ci, z.re.sinh(), ax, z.re),
        scaled_trig_prod(si, z.re.cosh(), ax, T::ONE),
    )
}

#[inline]
pub(crate) fn complex_cosh<T: RealField>(z: Complex<T>) -> Complex<T> {
    if z.im == T::ZERO {
        let im_zero = T::ZERO.copysign(if z.re >= T::ZERO { z.im } else { -z.im });
        return Complex::new(z.re.cosh(), im_zero);
    }
    if z.re == T::ZERO {
        return if z.im.is_finite() {
            Complex::new(z.im.cos(), z.re * z.im.sin())
        } else {
            Complex::new(T::NAN, T::ZERO)
        };
    }
    let (si, ci) = z.im.sin_cos();
    let ax = z.re.abs();
    Complex::new(
        scaled_trig_prod(ci, z.re.cosh(), ax, T::ONE),
        scaled_trig_prod(si, z.re.sinh(), ax, z.re),
    )
}

#[inline]
pub(crate) fn complex_tanh<T: RealField>(z: Complex<T>) -> Complex<T> {
    if z.re.is_nan() {
        return Complex::new(T::NAN, T::NAN);
    }
    if z.im == T::ZERO {
        return Complex::new(z.re.tanh(), z.im);
    }
    if is_inf(z.re) {
        let im_sign = if z.im.is_finite() {
            let (s, c) = z.im.sin_cos();
            s * c
        } else {
            z.im
        };
        return Complex::new(T::ONE.copysign(z.re), T::ZERO.copysign(im_sign));
    }
    if !z.im.is_finite() {
        return Complex::new(T::NAN, T::NAN);
    }
    if z.re == T::ZERO {
        return Complex::new(z.re, z.im.tan());
    }
    let (s, c) = z.im.sin_cos();
    if z.re.abs() > T::ONE {
        let t = (-T::TWO * z.re.abs()).exp();
        let one_minus_t = T::ONE - t;
        let four_t = T::from_f64(4.0) * t;
        let denom = one_minus_t * one_minus_t + four_t * c * c;
        let re = ((T::ONE - t * t) / denom).copysign(z.re);
        let im = (four_t * s * c) / denom;
        Complex::new(re, im)
    } else {
        let sh = z.re.sinh();
        let ch = z.re.cosh();
        let denom = sh * sh + c * c;
        if denom >= T::MIN_POSITIVE {
            Complex::new((sh * ch) / denom, (s * c) / denom)
        } else {
            let h = sh.hypot(c);
            Complex::new((sh / h) * (ch / h), (s / h) * (c / h))
        }
    }
}

#[inline]
pub(crate) fn complex_tan<T: RealField>(z: Complex<T>) -> Complex<T> {
    // tan(z) = -i * tanh(i * z) = -i * tanh(-im + i * re)
    let w = complex_tanh(Complex::new(-z.im, z.re));
    Complex::new(w.im, -w.re)
}

/// Returns `(asin_beta, acos_beta, arccosh_alpha)` in `[0, pi/2] x [0, pi/2] x [0, inf)` for `xa >= 0, ya >= 0`.
#[inline]
fn hft_asin_acos_core<T: RealField>(xa: T, ya: T) -> (T, T, T) {
    let safe_max = T::MAX_VALUE.sqrt() * T::from_f64(0.125);
    if xa > safe_max || ya > safe_max {
        let (nx, ny, e) = dyadic_normalize(xa, ya);
        let im = nx.hypot(ny).ln() + T::from_f64(f64::from(e + 1)) * T::TWO.ln();
        return (xa.atan2(ya), ya.atan2(xa), im);
    }
    if ya == T::ZERO && xa <= T::ONE {
        return (xa.asin(), xa.acos(), T::ZERO);
    }
    if xa < T::ONE && ya <= T::EPSILON.sqrt() * (T::ONE - xa) {
        let d = ((T::ONE - xa) * (T::ONE + xa)).sqrt();
        return (xa.asin(), xa.acos(), ya / d);
    }
    let r = (xa + T::ONE).hypot(ya);
    let s = (xa - T::ONE).hypot(ya);
    let alpha = T::HALF * (r + s);
    let r_term = (ya * ya) / (r + xa + T::ONE);
    let am = if xa < T::ONE {
        let one_m_x = T::ONE - xa;
        T::HALF * (r_term + (ya * ya) / (s + one_m_x))
    } else {
        T::HALF * (r_term + s + (xa - T::ONE))
    };
    let root_am = (am * (T::TWO + am)).sqrt();
    let im = goldberg_ln1p(am + root_am);
    let (asin_b, acos_b) = if xa < T::ONE {
        let alpha_m_x = T::HALF * (r_term + s + (T::ONE - xa));
        let cos_a = (alpha_m_x * (alpha + xa)).sqrt();
        (xa.atan2(cos_a), cos_a.atan2(xa))
    } else if ya == T::ZERO {
        (T::HALF * T::PI, T::ZERO)
    } else {
        let sin_scaled = xa * root_am;
        let cos_scaled = alpha * ya;
        (sin_scaled.atan2(cos_scaled), cos_scaled.atan2(sin_scaled))
    };
    (asin_b, acos_b, im)
}

#[inline]
pub(crate) fn complex_asin<T: RealField>(z: Complex<T>) -> Complex<T> {
    if z.re.is_nan() || z.im.is_nan() {
        if is_inf(z.im) {
            return Complex::new(T::NAN, z.im);
        }
        return Complex::new(T::NAN, T::NAN);
    }
    if is_inf(z.re) || is_inf(z.im) {
        let re = if is_inf(z.re) && is_inf(z.im) {
            (T::PI * T::from_f64(0.25)).copysign(z.re)
        } else if is_inf(z.re) {
            (T::HALF * T::PI).copysign(z.re)
        } else {
            T::ZERO.copysign(z.re)
        };
        return Complex::new(re, T::INFINITY.copysign(z.im));
    }
    let (asin_b, _, im_mag) = hft_asin_acos_core(z.re.abs(), z.im.abs());
    Complex::new(asin_b.copysign(z.re), im_mag.copysign(z.im))
}

#[inline]
pub(crate) fn complex_acos<T: RealField>(z: Complex<T>) -> Complex<T> {
    if z.re.is_nan() || z.im.is_nan() {
        if is_inf(z.im) {
            return Complex::new(T::NAN, -z.im);
        }
        return Complex::new(T::NAN, T::NAN);
    }
    if is_inf(z.re) || is_inf(z.im) {
        let re = if is_inf(z.re) && is_inf(z.im) {
            if z.re > T::ZERO {
                T::PI * T::from_f64(0.25)
            } else {
                T::PI * T::from_f64(0.75)
            }
        } else if is_inf(z.re) {
            if z.re > T::ZERO { T::ZERO } else { T::PI }
        } else {
            T::HALF * T::PI
        };
        return Complex::new(re, T::INFINITY.copysign(-z.im));
    }
    let (_, acos_b, im_mag) = hft_asin_acos_core(z.re.abs(), z.im.abs());
    let re = if z.re >= T::ZERO {
        acos_b
    } else {
        T::PI - acos_b
    };
    Complex::new(re, im_mag.copysign(-z.im))
}

#[inline]
pub(crate) fn complex_atan<T: RealField>(z: Complex<T>) -> Complex<T> {
    if z.re.is_nan() || z.im.is_nan() {
        return Complex::new(T::NAN, T::NAN);
    }
    if is_inf(z.re) || is_inf(z.im) {
        return Complex::new((T::HALF * T::PI).copysign(z.re), T::ZERO.copysign(z.im));
    }
    if z.im == T::ZERO {
        return Complex::new(z.re.atan(), z.im);
    }
    let xa = z.re.abs();
    let ya = z.im.abs();
    let safe_max = T::MAX_VALUE.sqrt() * T::from_f64(0.125);
    if xa > safe_max || ya > safe_max {
        let inv = smith_div(Complex::new(T::ONE, T::ZERO), z);
        return Complex::new((T::HALF * T::PI).copysign(z.re) - inv.re, -inv.im);
    }
    if xa == T::ZERO && ya == T::ONE {
        return Complex::new(T::ZERO.copysign(z.re), T::INFINITY.copysign(z.im));
    }
    let ym1 = ya - T::ONE;
    let denom_im = xa * xa + ym1 * ym1;
    let im_mag = if denom_im >= T::MIN_POSITIVE {
        T::from_f64(0.25) * goldberg_ln1p((T::from_f64(4.0) * ya) / denom_im)
    } else {
        let dh = xa.hypot(ym1);
        T::from_f64(0.25) * (T::from_f64(4.0) * ya).ln() - T::HALF * dh.ln()
    };
    let r2_approx = xa * xa + ya * ya;
    let one_minus_r2 = if r2_approx >= T::from_f64(0.75) && r2_approx <= T::from_f64(1.5) {
        -unit_circle_rad_sq_minus_one(xa, ya)
    } else {
        T::ONE - r2_approx
    };
    let re = T::HALF * (T::TWO * z.re).atan2(one_minus_r2);
    Complex::new(re, im_mag.copysign(z.im))
}
