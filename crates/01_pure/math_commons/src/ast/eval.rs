//! Dynamic evaluation engine for AST expressions supporting both real and complex numbers.
// [cite:math_commons]

#[path = "eval_scalar.rs"]
mod eval_scalar;

use super::expr::{Expr, Func};
use alloc::string::String;
pub(super) use eval_scalar::{
    EvalScalar, eval_binop, eval_func, eval_unary, lookup_universal_real_const,
};
use num_complex::Complex64;
#[cfg(feature = "std")]
use std::collections::HashMap;

/// Maximum allowed recursion and operand stack depth during expression evaluation.
pub const MAX_EVAL_DEPTH: usize = 64;

/// Errors that can occur during AST compilation or evaluation.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum EvalError {
    /// Variable was not defined in the scope.
    #[error("Unknown variable '{0}'")]
    UnknownVariable(String),

    /// Function was called with incorrect number of arguments.
    #[error("Function '{}' expected {expected} argument(s), found {found}", func.as_str())]
    WrongArgumentCount {
        /// Function.
        func: Func,
        /// Expected count.
        expected: usize,
        /// Actual count provided.
        found: usize,
    },

    /// Evaluation recursion or stack limit exceeded.
    #[error("Evaluation recursion limit exceeded (max depth {0})")]
    RecursionLimitExceeded(usize),

    /// Compiled instruction or AST node traversal budget exceeded.
    #[error("Compiled expression exceeds maximum limit of {0} instructions")]
    InstructionLimitExceeded(usize),

    /// Formatted string output budget exceeded.
    #[error("Formatted expression output exceeds maximum limit of {0} bytes")]
    OutputLimitExceeded(usize),

    /// Domain error (e.g. division by zero in strict mode).
    #[error("Domain evaluation error: {0}")]
    DomainError(String),
}

impl math_diagnostics::Diagnostic for EvalError {
    fn severity(&self) -> math_diagnostics::Severity {
        math_diagnostics::Severity::Error
    }

    fn visit_fields(&self, visitor: &mut dyn math_diagnostics::DiagnosticVisitor) {
        visitor.record_str("error_type", "EvalError");
        visitor.record_display("description", self);
        match self {
            Self::UnknownVariable(name) => {
                visitor.record_str("variable", name);
            }
            Self::WrongArgumentCount {
                func,
                expected,
                found,
            } => {
                visitor.record_display("function", &format_args!("{func:?}"));
                visitor.record_usize("expected_args", *expected);
                visitor.record_usize("found_args", *found);
            }
            Self::RecursionLimitExceeded(max_depth) => {
                visitor.record_usize("max_depth", *max_depth);
            }
            Self::InstructionLimitExceeded(max_instructions) => {
                visitor.record_usize("max_instructions", *max_instructions);
            }
            Self::OutputLimitExceeded(max_bytes) => {
                visitor.record_usize("max_output_bytes", *max_bytes);
            }
            Self::DomainError(reason) => {
                visitor.record_str("reason", reason);
            }
        }
    }
}

impl Expr {
    /// Evaluates the expression with the given variable map.
    #[cfg(feature = "std")]
    pub fn eval(&self, vars: &HashMap<String, f64>) -> Result<f64, EvalError> {
        self.eval_checked(0, &|name| lookup_var(vars, name))
    }

    /// Evaluates the expression with a `#![no_std]` `(name, value)` variable slice.
    pub fn eval_slice_vars(&self, vars: &[(&str, f64)]) -> Result<f64, EvalError> {
        self.eval_checked(0, &|name| lookup_var_slice(vars, name))
    }

    /// Evaluates the expression for an ODE solver given `t` (time), `y` (state), and parameter map.
    ///
    /// Optimized for high-throughput loops without per-step heap allocations.
    /// Returns `f64::NAN` on divergence or error.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn eval_2d(&self, t: f64, y: f64, params: &HashMap<String, f64>) -> f64 {
        self.eval_fast(0, &|name| {
            if name == "t" {
                Some(t)
            } else if name == "y" {
                Some(y)
            } else {
                lookup_var(params, name).or_else(|| {
                    if name.eq_ignore_ascii_case("t") {
                        Some(t)
                    } else if name.eq_ignore_ascii_case("y") {
                        Some(y)
                    } else {
                        None
                    }
                })
            }
        })
    }

    /// Evaluates an ODE expression given `t`, `y`, and a `#![no_std]` parameter slice.
    #[must_use]
    pub fn eval_2d_slice(&self, t: f64, y: f64, params: &[(&str, f64)]) -> f64 {
        self.eval_fast(0, &|name| {
            if name == "t" {
                Some(t)
            } else if name == "y" {
                Some(y)
            } else {
                lookup_var_slice(params, name).or_else(|| {
                    if name.eq_ignore_ascii_case("t") {
                        Some(t)
                    } else if name.eq_ignore_ascii_case("y") {
                        Some(y)
                    } else {
                        None
                    }
                })
            }
        })
    }

    /// Evaluates a 2D planar ODE expression given `t` (time), `x`, `y`, and parameter map.
    ///
    /// Optimized for high-throughput vector-field and phase-portrait loops without per-step heap allocations.
    /// Returns `f64::NAN` on divergence or error.
    #[cfg(feature = "std")]
    #[must_use]
    pub fn eval_planar(&self, t: f64, x: f64, y: f64, params: &HashMap<String, f64>) -> f64 {
        self.eval_fast(0, &|name| {
            if name == "t" {
                Some(t)
            } else if name == "x" {
                Some(x)
            } else if name == "y" {
                Some(y)
            } else {
                lookup_var(params, name).or_else(|| {
                    if name.eq_ignore_ascii_case("t") {
                        Some(t)
                    } else if name.eq_ignore_ascii_case("x") {
                        Some(x)
                    } else if name.eq_ignore_ascii_case("y") {
                        Some(y)
                    } else {
                        None
                    }
                })
            }
        })
    }

    /// Evaluates a 2D planar ODE expression given `t`, `x`, `y`, and a `#![no_std]` parameter slice.
    #[must_use]
    pub fn eval_planar_slice(&self, t: f64, x: f64, y: f64, params: &[(&str, f64)]) -> f64 {
        self.eval_fast(0, &|name| {
            if name == "t" {
                Some(t)
            } else if name == "x" {
                Some(x)
            } else if name == "y" {
                Some(y)
            } else {
                lookup_var_slice(params, name).or_else(|| {
                    if name.eq_ignore_ascii_case("t") {
                        Some(t)
                    } else if name.eq_ignore_ascii_case("x") {
                        Some(x)
                    } else if name.eq_ignore_ascii_case("y") {
                        Some(y)
                    } else {
                        None
                    }
                })
            }
        })
    }

    /// Evaluates the expression over complex numbers `Complex64`.
    #[cfg(feature = "std")]
    pub fn eval_complex(&self, vars: &HashMap<String, Complex64>) -> Result<Complex64, EvalError> {
        self.eval_checked(0, &|name| lookup_var(vars, name))
    }

    /// Evaluates the expression over complex numbers using a `#![no_std]` variable slice.
    pub fn eval_complex_slice_vars(
        &self,
        vars: &[(&str, Complex64)],
    ) -> Result<Complex64, EvalError> {
        self.eval_checked(0, &|name| lookup_var_slice(vars, name))
    }

    /// Evaluates the expression for conformal complex mapping given complex coordinate `z`.
    #[must_use]
    pub fn eval_complex_z(&self, z: Complex64) -> Complex64 {
        self.eval_fast(0, &|name| name.eq_ignore_ascii_case("z").then_some(z))
    }

    /// Evaluates the expression for complex recurrences given state `z` and parameter `c`.
    #[must_use]
    pub fn eval_complex_zc(&self, z: Complex64, c: Complex64) -> Complex64 {
        self.eval_fast(0, &|name| {
            if name.eq_ignore_ascii_case("z") {
                Some(z)
            } else if name.eq_ignore_ascii_case("c") {
                Some(c)
            } else {
                None
            }
        })
    }

    fn eval_checked<T: EvalScalar, F: Fn(&str) -> Option<T>>(
        &self,
        depth: usize,
        resolve_var: &F,
    ) -> Result<T, EvalError> {
        if depth > MAX_EVAL_DEPTH {
            return Err(EvalError::RecursionLimitExceeded(MAX_EVAL_DEPTH));
        }

        match self {
            Self::Number(n) => Ok(T::from_real(*n)),
            Self::Variable(name) => lookup_const(name)
                .or_else(|| resolve_var(name))
                .ok_or_else(|| EvalError::UnknownVariable(name.clone())),
            Self::Binary { op, left, right } => {
                let l = left.eval_checked(depth + 1, resolve_var)?;
                let r = right.eval_checked(depth + 1, resolve_var)?;
                Ok(eval_binop(*op, l, r))
            }
            Self::Unary { op, expr } => {
                Ok(eval_unary(*op, expr.eval_checked(depth + 1, resolve_var)?))
            }
            Self::Function { func, args } => {
                let expected = func.arity();
                if args.len() != expected {
                    return Err(EvalError::WrongArgumentCount {
                        func: *func,
                        expected,
                        found: args.len(),
                    });
                }
                let mut buf = [T::NAN; 3];
                for (slot, arg) in buf[..expected].iter_mut().zip(args.iter()) {
                    *slot = arg.eval_checked(depth + 1, resolve_var)?;
                }
                Ok(eval_func(*func, &buf[..expected]))
            }
        }
    }

    fn eval_fast<T: EvalScalar, F: Fn(&str) -> Option<T>>(
        &self,
        depth: usize,
        resolve_var: &F,
    ) -> T {
        if depth > MAX_EVAL_DEPTH {
            return T::NAN;
        }

        match self {
            Self::Number(n) => T::from_real(*n),
            Self::Variable(name) => lookup_const(name)
                .or_else(|| resolve_var(name))
                .unwrap_or(T::NAN),
            Self::Binary { op, left, right } => {
                let l = self_eval_fast(left, depth + 1, resolve_var);
                let r = self_eval_fast(right, depth + 1, resolve_var);
                eval_binop(*op, l, r)
            }
            Self::Unary { op, expr } => {
                eval_unary(*op, self_eval_fast(expr, depth + 1, resolve_var))
            }
            Self::Function { func, args } => {
                let expected = func.arity();
                if args.len() != expected {
                    return T::NAN;
                }
                let mut buf = [T::NAN; 3];
                for (slot, arg) in buf[..expected].iter_mut().zip(args.iter()) {
                    *slot = self_eval_fast(arg, depth + 1, resolve_var);
                }
                eval_func(*func, &buf[..expected])
            }
        }
    }
}

#[inline]
fn self_eval_fast<T: EvalScalar, F: Fn(&str) -> Option<T>>(
    expr: &Expr,
    depth: usize,
    resolve_var: &F,
) -> T {
    expr.eval_fast(depth, resolve_var)
}

#[cfg(feature = "std")]
fn lookup_var<V: Copy>(map: &HashMap<String, V>, name: &str) -> Option<V> {
    if let Some(&val) = map.get(name) {
        return Some(val);
    }
    map.iter()
        .find(|(k, _)| !matches!(k.as_str(), "t" | "y" | "x" | "z") && k.eq_ignore_ascii_case(name))
        .map(|(_, &v)| v)
}

fn lookup_var_slice<V: Copy>(vars: &[(&str, V)], name: &str) -> Option<V> {
    if let Some(&(_, val)) = vars.iter().find(|&&(k, _)| k == name) {
        return Some(val);
    }
    vars.iter()
        .find(|&&(k, _)| !matches!(k, "t" | "y" | "x" | "z") && k.eq_ignore_ascii_case(name))
        .map(|&(_, v)| v)
}

fn lookup_const<T: EvalScalar>(name: &str) -> Option<T> {
    lookup_universal_real_const(name)
        .map(T::from_real)
        .or_else(|| T::extra_const(name))
}
