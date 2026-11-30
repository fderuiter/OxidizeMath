// [cite:math_scalars]
//! Elementary `ComplexField` operations and singular-tangent guards for forward-mode [`Dual<T>`].

use crate::dual::Dual;
use crate::traits::{ComplexField, RealField, Ring};

#[inline]
fn dual_powf<T: RealField>(base: Dual<T>, exp: T) -> Dual<T> {
    if base.is_nan() || exp.is_nan() {
        return Dual::nan();
    }
    if exp == T::ZERO {
        return Dual::one();
    }
    if exp == T::ONE {
        return base;
    }
    let p = base.re.powf(exp);
    if p.is_nan() {
        return Dual::nan();
    }
    if base.eps == T::ZERO {
        return Dual::new(p, T::ZERO);
    }
    let d_pow = base.re.powf(exp - T::ONE);
    let dp = if d_pow.is_finite() || !p.is_finite() || base.re == T::ZERO {
        exp * d_pow * base.eps
    } else {
        exp * p * (base.eps / base.re)
    };
    Dual::new(p, dp)
}

#[inline]
fn dual_powc<T: RealField>(base: Dual<T>, exp: Dual<T>) -> Dual<T> {
    if base.is_nan() || exp.is_nan() {
        return Dual::nan();
    }
    if exp.eps == T::ZERO {
        return dual_powf(base, exp.re);
    }
    if base.re < T::ZERO {
        return Dual::nan();
    }
    let p = base.re.powf(exp.re);
    if p.is_nan() {
        return Dual::nan();
    }
    let t1 = if base.eps == T::ZERO || exp.re == T::ZERO {
        T::ZERO
    } else if exp.re == T::ONE {
        base.eps
    } else {
        exp.re * base.re.powf(exp.re - T::ONE) * base.eps
    };
    let t2 = if base.re == T::ZERO {
        if exp.re > T::ZERO {
            T::ZERO
        } else if exp.re == T::ZERO {
            T::NEG_INFINITY * exp.eps
        } else {
            p * T::NEG_INFINITY * exp.eps
        }
    } else if base.re == T::ONE {
        T::ZERO
    } else {
        p * base.re.ln() * exp.eps
    };
    Dual::new(p, t1 + t2)
}

#[inline]
fn dual_powi<T: RealField>(base: Dual<T>, n: i32) -> Dual<T> {
    if base.is_nan() {
        return if n == 0 { Dual::one() } else { Dual::nan() };
    }
    if n == 0 {
        return Dual::one();
    }
    if n == 1 {
        return base;
    }
    let p = base.re.powi(n);
    if p.is_nan() {
        return Dual::nan();
    }
    if base.eps == T::ZERO {
        return Dual::new(p, T::ZERO);
    }
    let nf = T::from_f64(f64::from(n));
    let d_pow = if let Some(nm1) = n.checked_sub(1) {
        base.re.powi(nm1)
    } else {
        base.re.powf(T::from_f64(f64::from(n) - 1.0))
    };
    let dp = if d_pow.is_finite() || !p.is_finite() || base.re == T::ZERO {
        nf * d_pow * base.eps
    } else {
        nf * p * (base.eps / base.re)
    };
    Dual::new(p, dp)
}

impl<T: RealField> ComplexField for Dual<T> {
    type Real = T;

    #[inline]
    fn from_real(re: T) -> Self {
        Self::new(re, T::ZERO)
    }
    #[inline]
    fn imag_unit() -> Self {
        Self::nan()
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
        T::ZERO
    }
    #[inline]
    fn conj(&self) -> Self {
        *self
    }
    #[inline]
    fn norm_sqr(&self) -> T {
        self.re * self.re
    }
    #[inline]
    fn modulus(&self) -> T {
        self.re.abs()
    }
    #[inline]
    fn scale_real(&self, factor: T) -> Self {
        Self::new(self.re * factor, self.eps * factor)
    }
    #[inline]
    fn is_finite(&self) -> bool {
        self.re.is_finite() && self.eps.is_finite()
    }
    #[inline]
    fn is_nan(&self) -> bool {
        self.re.is_nan() || self.eps.is_nan()
    }
    #[inline]
    fn abs(self) -> Self {
        let sign = if self.re > T::ZERO {
            T::ONE
        } else if self.re < T::ZERO {
            -T::ONE
        } else {
            T::ZERO
        };
        Self::new(self.re.abs(), self.eps * sign)
    }
    #[inline]
    fn sqrt(self) -> Self {
        let s = self.re.sqrt();
        let d = if s.is_nan() || self.eps.is_nan() {
            T::NAN
        } else if self.eps == T::ZERO {
            T::ZERO
        } else {
            self.eps / (T::TWO * s)
        };
        Self::new(s, d)
    }
    #[inline]
    fn exp(self) -> Self {
        let e = self.re.exp();
        let d = if e.is_nan() || self.eps.is_nan() {
            T::NAN
        } else if self.eps == T::ZERO {
            T::ZERO
        } else {
            self.eps * e
        };
        Self::new(e, d)
    }
    #[inline]
    fn ln(self) -> Self {
        let l = self.re.ln();
        let d = if l.is_nan() || self.eps.is_nan() {
            T::NAN
        } else if self.eps == T::ZERO {
            T::ZERO
        } else {
            self.eps / self.re
        };
        Self::new(l, d)
    }
    #[inline]
    fn log10(self) -> Self {
        let l = self.re.log10();
        let d = if l.is_nan() || self.eps.is_nan() {
            T::NAN
        } else if self.eps == T::ZERO {
            T::ZERO
        } else {
            (self.eps / self.re) / T::from_f64(core::f64::consts::LN_10)
        };
        Self::new(l, d)
    }
    #[inline]
    fn sin(self) -> Self {
        let (s, c) = self.re.sin_cos();
        Self::new(s, self.eps * c)
    }
    #[inline]
    fn cos(self) -> Self {
        let (s, c) = self.re.sin_cos();
        Self::new(c, -self.eps * s)
    }
    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.re.sin_cos();
        (Self::new(s, self.eps * c), Self::new(c, -self.eps * s))
    }
    #[inline]
    fn tan(self) -> Self {
        let t = self.re.tan();
        if t.is_nan() || self.eps.is_nan() {
            return Self::nan();
        }
        if self.eps == T::ZERO {
            return Self::new(t, T::ZERO);
        }
        let c = self.re.cos();
        Self::new(t, (self.eps / c) / c)
    }
    #[inline]
    fn sinh(self) -> Self {
        let sh = self.re.sinh();
        let d = if sh.is_nan() || self.eps.is_nan() {
            T::NAN
        } else if self.eps == T::ZERO {
            T::ZERO
        } else {
            self.eps * self.re.cosh()
        };
        Self::new(sh, d)
    }
    #[inline]
    fn cosh(self) -> Self {
        let ch = self.re.cosh();
        let d = if ch.is_nan() || self.eps.is_nan() {
            T::NAN
        } else if self.eps == T::ZERO {
            T::ZERO
        } else {
            self.eps * self.re.sinh()
        };
        Self::new(ch, d)
    }
    #[inline]
    fn tanh(self) -> Self {
        let t = self.re.tanh();
        if t.is_nan() || self.eps.is_nan() {
            return Self::nan();
        }
        if self.eps == T::ZERO {
            return Self::new(t, T::ZERO);
        }
        let d = if self.re.abs() > T::ONE {
            let e = (-self.re.abs()).exp();
            let sech = (T::TWO * e) / (T::ONE + e * e);
            (self.eps * sech) * sech
        } else {
            let ch = self.re.cosh();
            (self.eps / ch) / ch
        };
        Self::new(t, d)
    }
    #[inline]
    fn asin(self) -> Self {
        if self.re.is_nan() || self.eps.is_nan() || self.re.abs() > T::ONE {
            return Self::nan();
        }
        let val = self.re.asin();
        if self.eps == T::ZERO {
            return Self::new(val, T::ZERO);
        }
        let d = ((T::ONE - self.re) * (T::ONE + self.re)).sqrt();
        Self::new(val, self.eps / d)
    }
    #[inline]
    fn acos(self) -> Self {
        if self.re.is_nan() || self.eps.is_nan() || self.re.abs() > T::ONE {
            return Self::nan();
        }
        let val = self.re.acos();
        if self.eps == T::ZERO {
            return Self::new(val, T::ZERO);
        }
        let d = ((T::ONE - self.re) * (T::ONE + self.re)).sqrt();
        Self::new(val, -self.eps / d)
    }
    #[inline]
    fn atan(self) -> Self {
        let val = self.re.atan();
        if val.is_nan() || self.eps.is_nan() {
            return Self::nan();
        }
        if self.eps == T::ZERO {
            return Self::new(val, T::ZERO);
        }
        let d = if self.re.abs() > T::MAX_VALUE.sqrt() {
            (self.eps / self.re) / self.re
        } else {
            self.eps / (T::ONE + self.re * self.re)
        };
        Self::new(val, d)
    }
    #[inline]
    fn powf(self, exp: T) -> Self {
        dual_powf(self, exp)
    }
    #[inline]
    fn powc(self, exp: Self) -> Self {
        dual_powc(self, exp)
    }
    #[inline]
    fn powi(self, n: i32) -> Self {
        dual_powi(self, n)
    }
}
