// [cite:math_scalars]
//! `Complex<T>` implementations of [`RefOps`], [`Scalar`], [`Ring`], [`Field`], and [`ComplexField`].

use crate::ieee::powi_field;
use crate::traits::{ComplexField, Field, RealField, Ring};
pub use num_complex::{Complex, Complex32, Complex64};

#[path = "complex_trig.rs"]
mod complex_trig;

#[inline]
pub(crate) fn is_inf<T: RealField>(x: T) -> bool {
    !x.is_finite() && !x.is_nan()
}

#[inline]
fn dyadic_scale_factor<T: RealField>(exp: i32) -> T {
    T::from_f64(libm::scalbn(1.0, exp))
}

#[inline]
fn dyadic_bounds<T: RealField>() -> (i32, i32) {
    (
        libm::ilogb(T::MIN_POSITIVE.to_f64()),
        libm::ilogb(T::MAX_VALUE.to_f64()),
    )
}

#[inline]
pub(crate) fn dyadic_normalize<T: RealField>(x: T, y: T) -> (T, T, i32) {
    let m = x.abs().max(y.abs());
    let (min_exp, max_exp) = dyadic_bounds::<T>();
    let e = libm::ilogb(m.to_f64());
    let s1 = (-e).clamp(min_exp, max_exp);
    let s2 = -e - s1;
    let f1 = dyadic_scale_factor::<T>(s1);
    let mut nx = x * f1;
    let mut ny = y * f1;
    if s2 != 0 {
        let f2 = dyadic_scale_factor::<T>(s2);
        nx *= f2;
        ny *= f2;
    }
    (nx, ny, e)
}

#[inline]
fn dyadic_ldexp_pair<T: RealField>(x: T, y: T, exp: i32) -> Complex<T> {
    if exp == 0 {
        return Complex::new(x, y);
    }
    let (min_exp, max_exp) = dyadic_bounds::<T>();
    if exp >= min_exp && exp <= max_exp {
        let f = dyadic_scale_factor::<T>(exp);
        return Complex::new(x * f, y * f);
    }
    if exp < min_exp {
        if exp < 2 * min_exp - 60 {
            return Complex::new(T::ZERO.copysign(x), T::ZERO.copysign(y));
        }
        let s1 = (exp - min_exp).max(min_exp);
        let f1 = dyadic_scale_factor::<T>(s1);
        let f2 = dyadic_scale_factor::<T>(min_exp);
        return Complex::new((x * f1) * f2, (y * f1) * f2);
    }
    let mut rx = x;
    let mut ry = y;
    let mut rem = exp;
    for _ in 0..3 {
        if rem == 0 {
            break;
        }
        let step = rem.min(max_exp);
        let f = dyadic_scale_factor::<T>(step);
        rx *= f;
        ry *= f;
        rem -= step;
    }
    Complex::new(rx, ry)
}

#[inline]
fn smith_div_nonfinite<T: RealField>(lhs: Complex<T>, rhs: Complex<T>) -> Complex<T> {
    if lhs.re.is_nan() || lhs.im.is_nan() || rhs.re.is_nan() || rhs.im.is_nan() {
        return Complex::new(T::NAN, T::NAN);
    }
    if is_inf(rhs.re) || is_inf(rhs.im) {
        if is_inf(lhs.re) || is_inf(lhs.im) {
            return Complex::new(T::NAN, T::NAN);
        }
        let rc = if is_inf(rhs.re) {
            T::ONE.copysign(rhs.re)
        } else {
            T::ZERO.copysign(rhs.re)
        };
        let rd = if is_inf(rhs.im) {
            T::ONE.copysign(rhs.im)
        } else {
            T::ZERO.copysign(rhs.im)
        };
        return Complex::new(
            T::ZERO * (lhs.re * rc + lhs.im * rd),
            T::ZERO * (lhs.im * rc - lhs.re * rd),
        );
    }
    if rhs.re == T::ZERO && rhs.im == T::ZERO {
        return Complex::new(lhs.re / T::ZERO, lhs.im / T::ZERO);
    }
    let la = if is_inf(lhs.re) {
        T::ONE.copysign(lhs.re)
    } else {
        T::ZERO.copysign(lhs.re)
    };
    let lb = if is_inf(lhs.im) {
        T::ONE.copysign(lhs.im)
    } else {
        T::ZERO.copysign(lhs.im)
    };
    Complex::new(
        T::INFINITY * (la * rhs.re + lb * rhs.im),
        T::INFINITY * (lb * rhs.re - la * rhs.im),
    )
}

#[inline]
fn smith_div_core<T: RealField>(a: T, b: T, c: T, d: T) -> (T, T) {
    if c.abs() >= d.abs() {
        if d == T::ZERO {
            return (a / c, b / c);
        }
        let r = d / c;
        let denom = c + d * r;
        if r != T::ZERO {
            ((a + b * r) / denom, (b - a * r) / denom)
        } else {
            ((a + d * (b / c)) / c, (b - d * (a / c)) / c)
        }
    } else {
        if c == T::ZERO {
            return (b / d, -a / d);
        }
        let r = c / d;
        let denom = d + c * r;
        if r != T::ZERO {
            ((a * r + b) / denom, (b * r - a) / denom)
        } else {
            ((c * (a / d) + b) / d, (c * (b / d) - a) / d)
        }
    }
}

/// Overflow- and underflow-safe complex division $(a + bi) / (c + di)$ via Baudin-Smith rescaled arithmetic.
#[inline]
pub(crate) fn smith_div<T: RealField>(lhs: Complex<T>, rhs: Complex<T>) -> Complex<T> {
    if !lhs.re.is_finite()
        || !lhs.im.is_finite()
        || !rhs.re.is_finite()
        || !rhs.im.is_finite()
        || (rhs.re == T::ZERO && rhs.im == T::ZERO)
    {
        return smith_div_nonfinite(lhs, rhs);
    }
    let ab = lhs.re.abs().max(lhs.im.abs());
    if ab == T::ZERO {
        return Complex::new(
            T::ZERO.copysign(lhs.re * rhs.re + lhs.im * rhs.im),
            T::ZERO.copysign(lhs.im * rhs.re - lhs.re * rhs.im),
        );
    }
    let cd = rhs.re.abs().max(rhs.im.abs());
    let eps_bits = -libm::ilogb(T::EPSILON.to_f64()) + 2;
    let up_bits = 2 * eps_bits;
    let hi_thresh = T::MAX_VALUE * T::from_f64(0.25);
    let lo_thresh = T::MIN_POSITIVE * dyadic_scale_factor::<T>(eps_bits);
    let (mut a, mut b, mut c, mut d) = (lhs.re, lhs.im, rhs.re, rhs.im);
    let mut scale_exp = 0_i32;
    if cd >= hi_thresh {
        c *= T::from_f64(0.25);
        d *= T::from_f64(0.25);
        scale_exp -= 2;
    } else if cd < lo_thresh {
        let up = dyadic_scale_factor::<T>(up_bits);
        c *= up;
        d *= up;
        scale_exp += up_bits;
    }
    let cd_scaled = c.abs().max(d.abs());
    if ab >= hi_thresh {
        a *= T::from_f64(0.25);
        b *= T::from_f64(0.25);
        scale_exp += 2;
    } else if ab < lo_thresh || ab < cd_scaled * lo_thresh {
        let up = dyadic_scale_factor::<T>(up_bits);
        a *= up;
        b *= up;
        scale_exp -= up_bits;
    }
    let (qr, qi) = smith_div_core(a, b, c, d);
    dyadic_ldexp_pair(qr, qi, scale_exp)
}

#[inline]
fn complex_sqrt<T: RealField>(z: Complex<T>) -> Complex<T> {
    if is_inf(z.im) {
        return Complex::new(T::INFINITY, z.im);
    }
    if z.re.is_nan() || z.im.is_nan() {
        return Complex::new(T::NAN, T::NAN);
    }
    if is_inf(z.re) {
        return if z.re > T::ZERO {
            Complex::new(T::INFINITY, T::ZERO.copysign(z.im))
        } else {
            Complex::new(T::ZERO, T::INFINITY.copysign(z.im))
        };
    }
    if z.im == T::ZERO {
        return if z.re > T::ZERO {
            Complex::new(z.re.sqrt(), T::ZERO.copysign(z.im))
        } else if z.re < T::ZERO {
            Complex::new(T::ZERO, (-z.re).sqrt().copysign(z.im))
        } else {
            Complex::new(T::ZERO, T::ZERO.copysign(z.im))
        };
    }
    let (mut nx, mut ny, e) = dyadic_normalize(z.re, z.im);
    let k = e.div_euclid(2);
    if e.rem_euclid(2) != 0 {
        nx *= T::TWO;
        ny *= T::TWO;
    }
    let r = nx.hypot(ny);
    let scale = dyadic_scale_factor::<T>(k);
    if z.re >= T::ZERO {
        let u = (T::HALF * (r + nx)).sqrt() * scale;
        Complex::new(u, (z.im / u) * T::HALF)
    } else {
        let v_mag = (T::HALF * (r - nx)).sqrt() * scale;
        Complex::new((z.im.abs() / v_mag) * T::HALF, v_mag.copysign(z.im))
    }
}

#[inline]
fn complex_ln<T: RealField>(z: Complex<T>) -> Complex<T> {
    let arg = z.im.atan2(z.re);
    if !z.re.is_finite() || !z.im.is_finite() {
        return Complex::new(z.re.hypot(z.im).ln(), arg);
    }
    let ax = z.re.abs();
    let ay = z.im.abs();
    let hi = ax.max(ay);
    if hi == T::ZERO {
        return Complex::new(T::NEG_INFINITY, arg);
    }
    if hi >= T::from_f64(0.5) && hi <= T::from_f64(1.25) {
        let r2 = ax * ax + ay * ay;
        if r2 >= T::from_f64(0.75) && r2 <= T::from_f64(1.5) {
            let u = complex_trig::unit_circle_rad_sq_minus_one(ax, ay);
            return Complex::new(T::HALF * complex_trig::goldberg_ln1p(u), arg);
        }
    }
    let r = ax.hypot(ay);
    let re = if r.is_finite() && hi >= T::MIN_POSITIVE {
        r.ln()
    } else {
        let (nx, ny, e) = dyadic_normalize(ax, ay);
        nx.hypot(ny).ln() + T::from_f64(f64::from(e)) * T::TWO.ln()
    };
    Complex::new(re, arg)
}

#[inline]
fn complex_exp<T: RealField>(z: Complex<T>) -> Complex<T> {
    if z.im == T::ZERO {
        return Complex::new(z.re.exp(), z.im);
    }
    if z.re == T::NEG_INFINITY && z.im.is_finite() {
        let (s, c) = z.im.sin_cos();
        return Complex::new(T::ZERO * c, T::ZERO * s);
    }
    let (s, c) = z.im.sin_cos();
    let r = z.re.exp();
    if r.is_finite() || !z.re.is_finite() {
        let re = if c == T::ZERO { T::ZERO } else { r * c };
        let im = if s == T::ZERO { T::ZERO } else { r * s };
        return Complex::new(re, im);
    }
    let h = (z.re * T::HALF).exp();
    if h.is_finite() {
        let re = if c == T::ZERO { T::ZERO } else { (h * c) * h };
        let im = if s == T::ZERO { T::ZERO } else { (h * s) * h };
        Complex::new(re, im)
    } else {
        let re = if c == T::ZERO {
            T::ZERO
        } else {
            T::INFINITY.copysign(c)
        };
        let im = if s == T::ZERO {
            T::ZERO
        } else {
            T::INFINITY.copysign(s)
        };
        Complex::new(re, im)
    }
}

impl<T: RealField + num_traits::NumAssign> Ring for Complex<T> {
    #[inline]
    fn zero() -> Self {
        Self::new(T::ZERO, T::ZERO)
    }
    #[inline]
    fn one() -> Self {
        Self::new(T::ONE, T::ZERO)
    }
    #[inline]
    fn is_zero(&self) -> bool {
        self.re == T::ZERO && self.im == T::ZERO
    }
}

impl<T: RealField + num_traits::NumAssign> Field for Complex<T> {
    #[inline]
    fn ref_div(&self, rhs: &Self) -> Self {
        smith_div(*self, *rhs)
    }
    #[inline]
    fn try_inv(&self) -> Option<Self> {
        (!self.is_zero()).then(|| smith_div(Self::one(), *self))
    }
}

impl<T: RealField + num_traits::NumAssign> ComplexField for Complex<T> {
    type Real = T;

    #[inline]
    fn from_real(re: T) -> Self {
        Self::new(re, T::ZERO)
    }
    #[inline]
    fn imag_unit() -> Self {
        Self::new(T::ZERO, T::ONE)
    }
    #[inline]
    fn nan() -> Self {
        Self::new(T::NAN, T::NAN)
    }
    #[inline]
    fn real(&self) -> T {
        self.re
    }
    #[inline]
    fn imag(&self) -> T {
        self.im
    }
    #[inline]
    fn conj(&self) -> Self {
        Self::new(self.re, -self.im)
    }
    #[inline]
    fn norm_sqr(&self) -> T {
        self.re * self.re + self.im * self.im
    }
    #[inline]
    fn modulus(&self) -> T {
        self.re.hypot(self.im)
    }
    #[inline]
    fn scale_real(&self, factor: T) -> Self {
        Self::new(self.re * factor, self.im * factor)
    }
    #[inline]
    fn is_finite(&self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    #[inline]
    fn is_nan(&self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }
    #[inline]
    fn abs(self) -> Self {
        Self::new(self.re.hypot(self.im), T::ZERO)
    }
    #[inline]
    fn sqrt(self) -> Self {
        complex_sqrt(self)
    }
    #[inline]
    fn exp(self) -> Self {
        complex_exp(self)
    }
    #[inline]
    fn ln(self) -> Self {
        complex_ln(self)
    }
    #[inline]
    fn log10(self) -> Self {
        let inv_ln10 = T::ONE / T::from_f64(core::f64::consts::LN_10);
        let l = complex_ln(self);
        Self::new(l.re * inv_ln10, l.im * inv_ln10)
    }
    #[inline]
    fn sin(self) -> Self {
        complex_trig::complex_sin(self)
    }
    #[inline]
    fn cos(self) -> Self {
        complex_trig::complex_cos(self)
    }
    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        complex_trig::complex_sin_cos(self)
    }
    #[inline]
    fn tan(self) -> Self {
        complex_trig::complex_tan(self)
    }
    #[inline]
    fn sinh(self) -> Self {
        complex_trig::complex_sinh(self)
    }
    #[inline]
    fn cosh(self) -> Self {
        complex_trig::complex_cosh(self)
    }
    #[inline]
    fn tanh(self) -> Self {
        complex_trig::complex_tanh(self)
    }
    #[inline]
    fn asin(self) -> Self {
        complex_trig::complex_asin(self)
    }
    #[inline]
    fn acos(self) -> Self {
        complex_trig::complex_acos(self)
    }
    #[inline]
    fn atan(self) -> Self {
        complex_trig::complex_atan(self)
    }
    #[inline]
    fn powf(self, exp: T) -> Self {
        if self.is_zero() {
            return if exp > T::ZERO {
                Self::zero()
            } else if exp == T::ZERO {
                Self::one()
            } else {
                Self::nan()
            };
        }
        complex_exp(complex_ln(self).scale_real(exp))
    }
    #[inline]
    fn powc(self, exp: Self) -> Self {
        if exp.im == T::ZERO {
            return ComplexField::powf(self, exp.re);
        }
        if self.is_zero() {
            return if exp.re > T::ZERO {
                Self::zero()
            } else {
                Self::nan()
            };
        }
        complex_exp(exp * complex_ln(self))
    }
    #[inline]
    fn powi(self, n: i32) -> Self {
        powi_field(self, n)
    }
}
