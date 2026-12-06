//! Iterative LaTeX, Rust, and Python code generators for [`Expr`] bounded by [`MAX_EVAL_DEPTH`].
// [cite:math_commons]

#[path = "codegen_funcs.rs"]
mod codegen_funcs;

use super::eval::{EvalError, MAX_EVAL_DEPTH};
use super::expr::Expr;
use super::latex::{ParamLookup, format_latex_iterative, write_number};
use super::limits::{MAX_AST_NODES, MAX_CODEGEN_OUTPUT_BYTES};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
#[cfg(feature = "std")]
use codegen_funcs::lookup_param_map;
use codegen_funcs::{
    expr_uses_arg, lookup_param_slice, push_code_binary, push_code_func, push_code_unary,
    validate_rust_ident, write_code_scalar, write_code_symbol,
};
#[cfg(feature = "std")]
use std::collections::HashMap;

pub(super) enum CodeFrame<'a> {
    Eval(&'a Expr, u8, usize),
    Literal(&'static str),
}

#[derive(Clone, Copy)]
pub(super) enum CodeTarget<'a> {
    Rust {
        allowed_args: Option<&'a [&'a str]>,
    },
    Python {
        ode_state_index: bool,
        allowed_args: Option<&'a [&'a str]>,
    },
}

/// Formats a finite `f64` scalar using compact LaTeX integer/decimal notation.
pub fn format_latex_scalar(val: f64) -> Result<String, EvalError> {
    if !val.is_finite() {
        return Err(EvalError::DomainError(format!(
            "Scalar value must be finite, got {val}"
        )));
    }
    let mut out = String::new();
    write_number(&mut out, val);
    Ok(out)
}

/// Formats a finite `f64` scalar as an explicit typed Rust `_f64` literal.
pub fn format_rust_f64(val: f64) -> Result<String, EvalError> {
    let base = format_python_float(val)?;
    Ok(format!("{base}_f64"))
}

/// Formats a finite `f64` scalar as a round-trip Python floating-point literal.
pub fn format_python_float(val: f64) -> Result<String, EvalError> {
    if !val.is_finite() {
        return Err(EvalError::DomainError(format!(
            "Scalar value must be finite, got {val}"
        )));
    }
    let raw = format!("{val}");
    if !raw.contains('.') && !raw.contains('e') && !raw.contains('E') {
        Ok(format!("{raw}.0"))
    } else {
        Ok(raw)
    }
}

impl Expr {
    /// Converts the AST to a calibrated LaTeX string iteratively up to [`MAX_EVAL_DEPTH`].
    ///
    /// Substitutes finite values from `params` while keeping built-in constants
    /// (`pi`, `e`, `tau`) and default lowercase bound variables (`t`, `y`, `x`, `z`) symbolic.
    #[cfg(feature = "std")]
    pub fn to_latex_with_params(&self, params: &HashMap<String, f64>) -> Result<String, EvalError> {
        let lookup = |name: &str| lookup_param_map(params, name);
        format_latex_iterative(self, 0, Some((&lookup, MAX_EVAL_DEPTH)))
    }

    /// Converts the AST to a calibrated LaTeX string over a `#![no_std]` parameter slice.
    pub fn to_latex_with_param_slice(&self, params: &[(&str, f64)]) -> Result<String, EvalError> {
        let lookup = |name: &str| lookup_param_slice(params, name);
        format_latex_iterative(self, 0, Some((&lookup, MAX_EVAL_DEPTH)))
    }

    /// Converts the AST to a standalone Rust `f64` expression iteratively up to [`MAX_EVAL_DEPTH`].
    #[cfg(feature = "std")]
    pub fn to_rust_expr(&self, params: &HashMap<String, f64>) -> Result<String, EvalError> {
        let lookup = |name: &str| lookup_param_map(params, name);
        emit_code_iterative(self, &lookup, CodeTarget::Rust { allowed_args: None })
    }

    /// Converts the AST to a standalone Rust `f64` expression over a `#![no_std]` parameter slice.
    pub fn to_rust_expr_with_param_slice(
        &self,
        params: &[(&str, f64)],
    ) -> Result<String, EvalError> {
        let lookup = |name: &str| lookup_param_slice(params, name);
        emit_code_iterative(self, &lookup, CodeTarget::Rust { allowed_args: None })
    }

    /// Converts the AST to a standalone Rust `f64` expression over explicit bound `vars`.
    #[cfg(feature = "std")]
    pub fn to_rust_expr_with_vars(
        &self,
        vars: &[&str],
        params: &HashMap<String, f64>,
    ) -> Result<String, EvalError> {
        let lookup = |name: &str| lookup_param_map(params, name);
        emit_rust_expr_with_vars_lookup(self, vars, &lookup)
    }

    /// Converts the AST to a standalone Rust `f64` expression over explicit `vars` and parameter slice.
    pub fn to_rust_expr_with_vars_and_param_slice(
        &self,
        vars: &[&str],
        params: &[(&str, f64)],
    ) -> Result<String, EvalError> {
        let lookup = |name: &str| lookup_param_slice(params, name);
        emit_rust_expr_with_vars_lookup(self, vars, &lookup)
    }

    /// Converts the AST to a standalone public Rust `f64` function iteratively up to [`MAX_EVAL_DEPTH`].
    #[cfg(feature = "std")]
    pub fn to_rust_fn(
        &self,
        fn_name: &str,
        args: &[&str],
        params: &HashMap<String, f64>,
    ) -> Result<String, EvalError> {
        let lookup = |name: &str| lookup_param_map(params, name);
        emit_rust_fn_lookup(self, fn_name, args, &lookup)
    }

    /// Converts the AST to a standalone public Rust `f64` function using a `#![no_std]` parameter slice.
    pub fn to_rust_fn_with_param_slice(
        &self,
        fn_name: &str,
        args: &[&str],
        params: &[(&str, f64)],
    ) -> Result<String, EvalError> {
        let lookup = |name: &str| lookup_param_slice(params, name);
        emit_rust_fn_lookup(self, fn_name, args, &lookup)
    }

    /// Converts the AST to a `numpy`-compatible Python expression iteratively up to [`MAX_EVAL_DEPTH`].
    #[cfg(feature = "std")]
    pub fn to_python_expr(&self, params: &HashMap<String, f64>) -> Result<String, EvalError> {
        let lookup = |name: &str| lookup_param_map(params, name);
        emit_code_iterative(
            self,
            &lookup,
            CodeTarget::Python {
                ode_state_index: false,
                allowed_args: None,
            },
        )
    }

    /// Converts the AST to a `numpy`-compatible Python expression over a `#![no_std]` parameter slice.
    pub fn to_python_expr_with_param_slice(
        &self,
        params: &[(&str, f64)],
    ) -> Result<String, EvalError> {
        let lookup = |name: &str| lookup_param_slice(params, name);
        emit_code_iterative(
            self,
            &lookup,
            CodeTarget::Python {
                ode_state_index: false,
                allowed_args: None,
            },
        )
    }

    /// Converts the AST to a `numpy`-compatible Python expression over explicit bound `vars`.
    #[cfg(feature = "std")]
    pub fn to_python_expr_with_vars(
        &self,
        vars: &[&str],
        params: &HashMap<String, f64>,
    ) -> Result<String, EvalError> {
        let lookup = |name: &str| lookup_param_map(params, name);
        emit_python_expr_with_vars_lookup(self, vars, &lookup)
    }

    /// Converts the AST to a `numpy`-compatible Python expression over explicit `vars` and parameter slice.
    pub fn to_python_expr_with_vars_and_param_slice(
        &self,
        vars: &[&str],
        params: &[(&str, f64)],
    ) -> Result<String, EvalError> {
        let lookup = |name: &str| lookup_param_slice(params, name);
        emit_python_expr_with_vars_lookup(self, vars, &lookup)
    }

    /// Converts the AST to a `scipy.integrate.solve_ivp` Python expression (`y` mapped to `y[0]`).
    #[cfg(feature = "std")]
    pub fn to_python_ode_rhs(&self, params: &HashMap<String, f64>) -> Result<String, EvalError> {
        let lookup = |name: &str| lookup_param_map(params, name);
        emit_code_iterative(
            self,
            &lookup,
            CodeTarget::Python {
                ode_state_index: true,
                allowed_args: None,
            },
        )
    }

    /// Converts the AST to a `scipy.integrate.solve_ivp` Python expression over a `#![no_std]` parameter slice.
    pub fn to_python_ode_rhs_with_param_slice(
        &self,
        params: &[(&str, f64)],
    ) -> Result<String, EvalError> {
        let lookup = |name: &str| lookup_param_slice(params, name);
        emit_code_iterative(
            self,
            &lookup,
            CodeTarget::Python {
                ode_state_index: true,
                allowed_args: None,
            },
        )
    }
}

fn emit_rust_expr_with_vars_lookup(
    expr: &Expr,
    vars: &[&str],
    lookup: ParamLookup<'_>,
) -> Result<String, EvalError> {
    for v in vars {
        validate_rust_ident(v)?;
    }
    emit_code_iterative(
        expr,
        lookup,
        CodeTarget::Rust {
            allowed_args: Some(vars),
        },
    )
}

fn emit_python_expr_with_vars_lookup(
    expr: &Expr,
    vars: &[&str],
    lookup: ParamLookup<'_>,
) -> Result<String, EvalError> {
    for v in vars {
        validate_rust_ident(v)?;
    }
    emit_code_iterative(
        expr,
        lookup,
        CodeTarget::Python {
            ode_state_index: false,
            allowed_args: Some(vars),
        },
    )
}

fn emit_rust_fn_lookup(
    expr: &Expr,
    fn_name: &str,
    args: &[&str],
    lookup: ParamLookup<'_>,
) -> Result<String, EvalError> {
    validate_rust_ident(fn_name)?;
    for arg in args {
        validate_rust_ident(arg)?;
    }
    let body = emit_code_iterative(
        expr,
        lookup,
        CodeTarget::Rust {
            allowed_args: Some(args),
        },
    )?;
    let sig_args = args
        .iter()
        .map(|a| {
            if a.starts_with('_') || expr_uses_arg(expr, a) {
                format!("{a}: f64")
            } else {
                format!("_{a}: f64")
            }
        })
        .collect::<Vec<_>>()
        .join(", ");
    Ok(format!(
        "pub fn {fn_name}({sig_args}) -> f64 {{\n    {body}\n}}"
    ))
}

fn emit_code_iterative<'a>(
    root: &'a Expr,
    lookup: ParamLookup<'_>,
    target: CodeTarget<'a>,
) -> Result<String, EvalError> {
    let mut out = String::new();
    let mut visited_nodes = 0usize;
    let mut stack = vec![CodeFrame::Eval(root, 0, 0)];
    while let Some(frame) = stack.pop() {
        match frame {
            CodeFrame::Literal(lit) => {
                if out.len() + lit.len() > MAX_CODEGEN_OUTPUT_BYTES {
                    return Err(EvalError::OutputLimitExceeded(MAX_CODEGEN_OUTPUT_BYTES));
                }
                out.push_str(lit);
            }
            CodeFrame::Eval(expr, parent_prec, depth) => {
                if depth > MAX_EVAL_DEPTH {
                    return Err(EvalError::RecursionLimitExceeded(MAX_EVAL_DEPTH));
                }
                visited_nodes += 1;
                if visited_nodes > MAX_AST_NODES {
                    return Err(EvalError::InstructionLimitExceeded(MAX_AST_NODES));
                }
                step_code_frame(
                    expr,
                    parent_prec,
                    depth,
                    lookup,
                    target,
                    &mut stack,
                    &mut out,
                )?;
                if out.len() > MAX_CODEGEN_OUTPUT_BYTES {
                    return Err(EvalError::OutputLimitExceeded(MAX_CODEGEN_OUTPUT_BYTES));
                }
            }
        }
    }
    Ok(out)
}

fn step_code_frame<'a>(
    expr: &'a Expr,
    parent_prec: u8,
    depth: usize,
    lookup: ParamLookup<'_>,
    target: CodeTarget<'a>,
    stack: &mut Vec<CodeFrame<'a>>,
    out: &mut String,
) -> Result<(), EvalError> {
    match expr {
        Expr::Number(n) => write_code_scalar(*n, parent_prec, target, out),
        Expr::Variable(name) => write_code_symbol(name, parent_prec, lookup, target, out),
        Expr::Binary { op, left, right } => {
            push_code_binary(
                *op,
                (left, right),
                parent_prec,
                depth + 1,
                target,
                stack,
                out,
            );
            Ok(())
        }
        Expr::Unary { op, expr } => {
            push_code_unary(*op, expr, parent_prec, depth + 1, target, stack, out);
            Ok(())
        }
        Expr::Function { func, args } => push_code_func(*func, args, depth + 1, target, stack, out),
    }
}
