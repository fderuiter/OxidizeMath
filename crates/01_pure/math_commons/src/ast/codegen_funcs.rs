//! Function-call Rust and Python AST code generation helpers supporting unary, binary, and ternary [`Func`]s.
// [cite:math_commons]

use super::{CodeFrame, CodeTarget, format_python_float, format_rust_f64};
use crate::ast::eval::EvalError;
use crate::ast::expr::{BinaryOp, Expr, Func, UnaryOp};
use crate::ast::latex::ParamLookup;
use crate::ast::limits::MAX_AST_NODES;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
#[cfg(feature = "std")]
use std::collections::HashMap;

#[cfg(feature = "std")]
pub(super) fn lookup_param_map(params: &HashMap<String, f64>, name: &str) -> Option<f64> {
    if let Some(&val) = params.get(name) {
        return Some(val);
    }
    params
        .iter()
        .find(|(k, _)| {
            !matches!(k.as_str(), "t" | "y" | "x" | "z")
                && !matches!(name, "t" | "y" | "x" | "z")
                && k.eq_ignore_ascii_case(name)
        })
        .map(|(_, &v)| v)
}

pub(super) fn lookup_param_slice(params: &[(&str, f64)], name: &str) -> Option<f64> {
    if let Some(&(_, val)) = params.iter().find(|&&(k, _)| k == name) {
        return Some(val);
    }
    params
        .iter()
        .find(|&&(k, _)| {
            !matches!(k, "t" | "y" | "x" | "z")
                && !matches!(name, "t" | "y" | "x" | "z")
                && k.eq_ignore_ascii_case(name)
        })
        .map(|&(_, v)| v)
}

pub(super) fn expr_uses_arg(root: &Expr, target_arg: &str) -> bool {
    let mut stack = vec![root];
    let mut visited = 0usize;
    while let Some(node) = stack.pop() {
        visited += 1;
        if visited > MAX_AST_NODES {
            break;
        }
        match node {
            Expr::Number(_) => {}
            Expr::Variable(v) if v == target_arg => return true,
            Expr::Variable(_) => {}
            Expr::Unary { expr, .. } => stack.push(expr),
            Expr::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Function { args, .. } => stack.extend(args.iter()),
        }
    }
    false
}

pub(super) fn validate_rust_ident(ident: &str) -> Result<(), EvalError> {
    let mut chars = ident.chars();
    let Some(first) = chars.next() else {
        return Err(EvalError::DomainError(
            "Rust identifier cannot be empty".to_string(),
        ));
    };
    if !(first.is_ascii_alphabetic() || first == '_')
        || !chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Err(EvalError::DomainError(format!(
            "Invalid Rust identifier '{ident}'"
        )));
    }
    Ok(())
}

pub(super) fn push_code_func<'a>(
    func: Func,
    args: &'a [Expr],
    next_depth: usize,
    target: CodeTarget<'a>,
    stack: &mut Vec<CodeFrame<'a>>,
    out: &mut String,
) -> Result<(), EvalError> {
    let expected = func.arity();
    if args.len() != expected {
        return Err(EvalError::WrongArgumentCount {
            func,
            expected,
            found: args.len(),
        });
    }
    match target {
        CodeTarget::Rust { .. } => push_rust_func(func, args, next_depth, stack, out),
        CodeTarget::Python { .. } => push_python_func(func, args, next_depth, stack, out),
    }
    Ok(())
}

fn push_rust_func<'a>(
    func: Func,
    args: &'a [Expr],
    next_depth: usize,
    stack: &mut Vec<CodeFrame<'a>>,
    out: &mut String,
) {
    match func {
        Func::Step => {
            out.push_str("{ let _v = ");
            stack.push(CodeFrame::Literal(
                "; if _v.is_nan() { f64::NAN } else if _v < 0.0_f64 { 0.0_f64 } else { 1.0_f64 } }",
            ));
            stack.push(CodeFrame::Eval(&args[0], 0, next_depth));
        }
        Func::Rect => {
            out.push_str("{ let _v = ");
            stack.push(CodeFrame::Literal(
                "; if _v.is_nan() { f64::NAN } else if _v.abs() <= 0.5_f64 { 1.0_f64 } else { 0.0_f64 } }",
            ));
            stack.push(CodeFrame::Eval(&args[0], 0, next_depth));
        }
        Func::Min | Func::Max | Func::Atan2 => {
            let method = match func {
                Func::Min => ".min(",
                Func::Max => ".max(",
                Func::Atan2 => ".atan2(",
                _ => unreachable!(),
            };
            stack.push(CodeFrame::Literal(")"));
            stack.push(CodeFrame::Eval(&args[1], 0, next_depth));
            stack.push(CodeFrame::Literal(method));
            stack.push(CodeFrame::Eval(&args[0], 2, next_depth));
        }
        Func::Clamp => {
            out.push_str("{ let (_x, _lo, _hi) = (");
            stack.push(CodeFrame::Literal(
                "); if _lo > _hi { f64::NAN } else { _x.max(_lo).min(_hi) } }",
            ));
            stack.push(CodeFrame::Eval(&args[2], 0, next_depth));
            stack.push(CodeFrame::Literal(", "));
            stack.push(CodeFrame::Eval(&args[1], 0, next_depth));
            stack.push(CodeFrame::Literal(", "));
            stack.push(CodeFrame::Eval(&args[0], 0, next_depth));
        }
        _ => {
            stack.push(CodeFrame::Literal(rust_unary_method_suffix(func)));
            stack.push(CodeFrame::Eval(&args[0], 2, next_depth));
        }
    }
}

fn push_python_func<'a>(
    func: Func,
    args: &'a [Expr],
    next_depth: usize,
    stack: &mut Vec<CodeFrame<'a>>,
    out: &mut String,
) {
    match func {
        Func::Step => {
            out.push_str("np.heaviside(");
            stack.push(CodeFrame::Literal(", 1.0)"));
            stack.push(CodeFrame::Eval(&args[0], 0, next_depth));
        }
        Func::Rect => {
            out.push_str("np.heaviside(0.5 - np.abs(");
            stack.push(CodeFrame::Literal("), 1.0)"));
            stack.push(CodeFrame::Eval(&args[0], 0, next_depth));
        }
        Func::Min | Func::Max | Func::Atan2 => {
            let prefix = match func {
                Func::Min => "np.minimum(",
                Func::Max => "np.maximum(",
                Func::Atan2 => "np.arctan2(",
                _ => unreachable!(),
            };
            out.push_str(prefix);
            stack.push(CodeFrame::Literal(")"));
            stack.push(CodeFrame::Eval(&args[1], 0, next_depth));
            stack.push(CodeFrame::Literal(", "));
            stack.push(CodeFrame::Eval(&args[0], 0, next_depth));
        }
        Func::Clamp => {
            out.push_str("(lambda _x, _lo, _hi: np.where(_lo > _hi, np.nan, np.minimum(np.maximum(_x, _lo), _hi)))(");
            stack.push(CodeFrame::Literal(")"));
            stack.push(CodeFrame::Eval(&args[2], 0, next_depth));
            stack.push(CodeFrame::Literal(", "));
            stack.push(CodeFrame::Eval(&args[1], 0, next_depth));
            stack.push(CodeFrame::Literal(", "));
            stack.push(CodeFrame::Eval(&args[0], 0, next_depth));
        }
        _ => {
            out.push_str(python_unary_func_prefix(func));
            stack.push(CodeFrame::Literal(")"));
            stack.push(CodeFrame::Eval(&args[0], 0, next_depth));
        }
    }
}

const fn rust_unary_method_suffix(func: Func) -> &'static str {
    match func {
        Func::Sin => ".sin()",
        Func::Cos => ".cos()",
        Func::Tan => ".tan()",
        Func::Exp => ".exp()",
        Func::Ln => ".ln()",
        Func::Log10 => ".log10()",
        Func::Sqrt => ".sqrt()",
        Func::Abs => ".abs()",
        Func::Sinh => ".sinh()",
        Func::Cosh => ".cosh()",
        Func::Tanh => ".tanh()",
        Func::Asin => ".asin()",
        Func::Acos => ".acos()",
        Func::Atan => ".atan()",
        Func::Min | Func::Max | Func::Clamp | Func::Step | Func::Rect | Func::Atan2 => "",
    }
}

const fn python_unary_func_prefix(func: Func) -> &'static str {
    match func {
        Func::Sin => "np.sin(",
        Func::Cos => "np.cos(",
        Func::Tan => "np.tan(",
        Func::Exp => "np.exp(",
        Func::Ln => "np.log(",
        Func::Log10 => "np.log10(",
        Func::Sqrt => "np.sqrt(",
        Func::Abs => "np.abs(",
        Func::Sinh => "np.sinh(",
        Func::Cosh => "np.cosh(",
        Func::Tanh => "np.tanh(",
        Func::Asin => "np.arcsin(",
        Func::Acos => "np.arccos(",
        Func::Atan => "np.arctan(",
        Func::Min | Func::Max | Func::Clamp | Func::Step | Func::Rect | Func::Atan2 => "",
    }
}

pub(super) fn write_code_scalar(
    val: f64,
    parent_prec: u8,
    target: CodeTarget<'_>,
    out: &mut String,
) -> Result<(), EvalError> {
    let wrap = val < 0.0 && parent_prec >= 2;
    if wrap {
        out.push('(');
    }
    let formatted = match target {
        CodeTarget::Rust { .. } => format_rust_f64(val)?,
        CodeTarget::Python { .. } => format_python_float(val)?,
    };
    out.push_str(&formatted);
    if wrap {
        out.push(')');
    }
    Ok(())
}

fn write_builtin_code_const(name: &str, target: CodeTarget<'_>, out: &mut String) -> bool {
    if name.eq_ignore_ascii_case("pi") {
        out.push_str(match target {
            CodeTarget::Rust { .. } => "std::f64::consts::PI",
            CodeTarget::Python { .. } => "np.pi",
        });
        true
    } else if name.eq_ignore_ascii_case("e") {
        out.push_str(match target {
            CodeTarget::Rust { .. } => "std::f64::consts::E",
            CodeTarget::Python { .. } => "np.e",
        });
        true
    } else if name.eq_ignore_ascii_case("tau") {
        out.push_str(match target {
            CodeTarget::Rust { .. } => "std::f64::consts::TAU",
            CodeTarget::Python { .. } => "(2.0 * np.pi)",
        });
        true
    } else {
        false
    }
}

pub(super) fn write_code_symbol(
    name: &str,
    parent_prec: u8,
    lookup: ParamLookup<'_>,
    target: CodeTarget<'_>,
    out: &mut String,
) -> Result<(), EvalError> {
    if write_builtin_code_const(name, target, out) {
        return Ok(());
    }
    let allowed_opt = match target {
        CodeTarget::Rust { allowed_args } | CodeTarget::Python { allowed_args, .. } => allowed_args,
    };
    if let Some(args) = allowed_opt {
        if let Some(&arg) = args.iter().find(|&&a| a == name) {
            out.push_str(arg);
            return Ok(());
        }
        if let Some(val) = lookup(name) {
            if !val.is_finite() {
                return Err(EvalError::DomainError(format!(
                    "Parameter '{name}' must be finite, got {val}"
                )));
            }
            return write_code_scalar(val, parent_prec, target, out);
        }
        return Err(EvalError::UnknownVariable(name.to_string()));
    }

    if matches!(name, "t" | "y" | "x" | "z") {
        return write_default_bound_symbol(name, target, out);
    }
    if let Some(val) = lookup(name) {
        if !val.is_finite() {
            return Err(EvalError::DomainError(format!(
                "Parameter '{name}' must be finite, got {val}"
            )));
        }
        return write_code_scalar(val, parent_prec, target, out);
    }
    if name.eq_ignore_ascii_case("t")
        || name.eq_ignore_ascii_case("y")
        || name.eq_ignore_ascii_case("x")
        || name.eq_ignore_ascii_case("z")
    {
        return write_default_bound_symbol(name, target, out);
    }
    Err(EvalError::UnknownVariable(name.to_string()))
}

fn write_default_bound_symbol(
    name: &str,
    target: CodeTarget<'_>,
    out: &mut String,
) -> Result<(), EvalError> {
    if matches!(
        target,
        CodeTarget::Python {
            ode_state_index: true,
            ..
        }
    ) && name.eq_ignore_ascii_case("y")
    {
        out.push_str("y[0]");
    } else {
        out.push_str(&name.to_ascii_lowercase());
    }
    Ok(())
}

pub(super) fn push_code_binary<'a>(
    op: BinaryOp,
    (left, right): (&'a Expr, &'a Expr),
    parent_prec: u8,
    next_depth: usize,
    target: CodeTarget<'a>,
    stack: &mut Vec<CodeFrame<'a>>,
    out: &mut String,
) {
    if matches!(target, CodeTarget::Rust { .. }) && op == BinaryOp::Pow {
        stack.push(CodeFrame::Literal(")"));
        stack.push(CodeFrame::Eval(right, 0, next_depth));
        stack.push(CodeFrame::Literal(".powf("));
        stack.push(CodeFrame::Eval(left, 2, next_depth));
        return;
    }
    let (sep, left_prec) = match op {
        BinaryOp::Add => (" + ", 1),
        BinaryOp::Sub => (" - ", 1),
        BinaryOp::Mul => (" * ", 1),
        BinaryOp::Div => (" / ", 1),
        BinaryOp::Pow => (" ** ", 2),
    };
    if parent_prec >= 1 {
        out.push('(');
        stack.push(CodeFrame::Literal(")"));
    }
    stack.push(CodeFrame::Eval(right, 2, next_depth));
    stack.push(CodeFrame::Literal(sep));
    stack.push(CodeFrame::Eval(left, left_prec, next_depth));
}

pub(super) fn push_code_unary<'a>(
    op: UnaryOp,
    inner: &'a Expr,
    parent_prec: u8,
    next_depth: usize,
    target: CodeTarget<'a>,
    stack: &mut Vec<CodeFrame<'a>>,
    out: &mut String,
) {
    if matches!(target, CodeTarget::Rust { .. }) && op == UnaryOp::Pos {
        stack.push(CodeFrame::Eval(inner, parent_prec, next_depth));
        return;
    }
    if parent_prec >= 2 {
        out.push('(');
        stack.push(CodeFrame::Literal(")"));
    }
    out.push(match op {
        UnaryOp::Pos => '+',
        UnaryOp::Neg => '-',
    });
    stack.push(CodeFrame::Eval(inner, 2, next_depth));
}
