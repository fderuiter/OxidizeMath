//! Scalar evaluation traits and elementary operator dispatch for [`super::Expr`].
// [cite:math_commons]

use crate::ast::expr::{BinaryOp, Func, UnaryOp};
use core::f64::consts::{E, PI, TAU};
use num_complex::{Complex64, ComplexFloat};

pub(crate) trait EvalScalar: ComplexFloat<Real = f64> {
    const NAN: Self;

    fn from_real(val: f64) -> Self;
    fn imag_unit() -> Self;
    fn real_part(self) -> f64;
    fn is_invalid_scalar(self) -> bool;
    fn div_checked(self, rhs: Self) -> Self;
    fn pow_scalar(self, rhs: Self) -> Self;
    fn extra_const(name: &str) -> Option<Self> {
        let _ = name;
        None
    }
}

impl EvalScalar for f64 {
    const NAN: Self = f64::NAN;

    fn from_real(val: f64) -> Self {
        val
    }

    fn imag_unit() -> Self {
        f64::NAN
    }

    fn real_part(self) -> f64 {
        self
    }

    fn is_invalid_scalar(self) -> bool {
        self.is_nan()
    }

    fn div_checked(self, rhs: Self) -> Self {
        if rhs == 0.0 { f64::NAN } else { self / rhs }
    }

    fn pow_scalar(self, rhs: Self) -> Self {
        libm::pow(self, rhs)
    }
}

impl EvalScalar for Complex64 {
    const NAN: Self = Self::new(f64::NAN, f64::NAN);

    fn from_real(val: f64) -> Self {
        Self::new(val, 0.0)
    }

    fn imag_unit() -> Self {
        Self::i()
    }

    fn real_part(self) -> f64 {
        self.re
    }

    fn is_invalid_scalar(self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }

    fn div_checked(self, rhs: Self) -> Self {
        if rhs.norm_sqr() < 1e-12 {
            Self::NAN
        } else {
            self / rhs
        }
    }

    fn pow_scalar(self, rhs: Self) -> Self {
        if rhs.im == 0.0 {
            self.powf(rhs.re)
        } else {
            self.powc(rhs)
        }
    }

    fn extra_const(name: &str) -> Option<Self> {
        name.eq_ignore_ascii_case("i").then(Self::i)
    }
}

#[inline]
pub(crate) fn eval_unary<T: EvalScalar>(op: UnaryOp, val: T) -> T {
    match op {
        UnaryOp::Pos => val,
        UnaryOp::Neg => -val,
    }
}

#[inline]
pub(crate) fn eval_binop<T: EvalScalar>(op: BinaryOp, l: T, r: T) -> T {
    match op {
        BinaryOp::Add => l + r,
        BinaryOp::Sub => l - r,
        BinaryOp::Mul => l * r,
        BinaryOp::Div => l.div_checked(r),
        BinaryOp::Pow => l.pow_scalar(r),
    }
}

pub(crate) fn eval_func<T: EvalScalar>(func: Func, args: &[T]) -> T {
    if args.len() != func.arity() {
        return T::NAN;
    }
    match func {
        Func::Sin => args[0].sin(),
        Func::Cos => args[0].cos(),
        Func::Tan => args[0].tan(),
        Func::Exp => args[0].exp(),
        Func::Ln => args[0].ln(),
        Func::Log10 => args[0].log10(),
        Func::Sqrt => args[0].sqrt(),
        Func::Abs => T::from_real(args[0].abs()),
        Func::Sinh => args[0].sinh(),
        Func::Cosh => args[0].cosh(),
        Func::Tanh => args[0].tanh(),
        Func::Asin => args[0].asin(),
        Func::Acos => args[0].acos(),
        Func::Atan => args[0].atan(),
        Func::Step | Func::Rect | Func::Min | Func::Max | Func::Clamp | Func::Atan2 => {
            eval_real_projected_func(func, args)
        }
    }
}

fn eval_real_projected_func<T: EvalScalar>(func: Func, args: &[T]) -> T {
    if args.iter().any(|v| v.is_invalid_scalar()) {
        return T::NAN;
    }
    let val = match func {
        Func::Step => {
            if args[0].real_part() < 0.0 {
                0.0
            } else {
                1.0
            }
        }
        Func::Rect => {
            if libm::fabs(args[0].real_part()) <= 0.5 {
                1.0
            } else {
                0.0
            }
        }
        Func::Min => args[0].real_part().min(args[1].real_part()),
        Func::Max => args[0].real_part().max(args[1].real_part()),
        Func::Atan2 => libm::atan2(args[0].real_part(), args[1].real_part()),
        Func::Clamp => {
            let x = args[0].real_part();
            let lo = args[1].real_part();
            let hi = args[2].real_part();
            if lo > hi { f64::NAN } else { x.max(lo).min(hi) }
        }
        _ => f64::NAN,
    };
    if val.is_nan() {
        T::NAN
    } else {
        T::from_real(val)
    }
}

pub(crate) fn lookup_universal_real_const(name: &str) -> Option<f64> {
    if name.eq_ignore_ascii_case("pi") {
        Some(PI)
    } else if name.eq_ignore_ascii_case("e") {
        Some(E)
    } else if name.eq_ignore_ascii_case("tau") {
        Some(TAU)
    } else {
        None
    }
}
