//! Iterative parameter binding and variable validation for symbolic complex WGSL/GLSL shaders.
// [cite:math_commons]

use super::eval::MAX_EVAL_DEPTH;
use super::expr::{BinaryOp, Expr, Func, UnaryOp, is_universal_constant};
use super::shader::ShaderEmitError;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

enum BindFrame<'a> {
    Visit { expr: &'a Expr, depth: usize },
    Unary(UnaryOp),
    Binary(BinaryOp),
    Func { func: Func, arity: usize },
}

fn visit_bind_node<'a>(
    expr: &'a Expr,
    depth: usize,
    params: &BTreeMap<String, f64>,
    axes: &[&str],
    work: &mut Vec<BindFrame<'a>>,
    out: &mut Vec<Expr>,
) -> Result<(), ShaderEmitError> {
    if depth > MAX_EVAL_DEPTH {
        return Err(ShaderEmitError::RecursionLimitExceeded(MAX_EVAL_DEPTH));
    }
    match expr {
        Expr::Number(v) => out.push(Expr::Number(*v)),
        Expr::Variable(name) => {
            let is_axis = axes.iter().any(|ax| name.eq_ignore_ascii_case(ax));
            let is_reserved =
                is_axis || name.eq_ignore_ascii_case("i") || is_universal_constant(name);
            if !is_reserved && let Some(&val) = params.get(name) {
                if !val.is_finite() {
                    return Err(ShaderEmitError::NonFiniteLiteral);
                }
                out.push(Expr::Number(val));
                return Ok(());
            }
            out.push(Expr::Variable(name.clone()));
        }
        Expr::Unary { op, expr: inner } => {
            work.push(BindFrame::Unary(*op));
            work.push(BindFrame::Visit {
                expr: inner,
                depth: depth + 1,
            });
        }
        Expr::Binary { op, left, right } => {
            work.push(BindFrame::Binary(*op));
            work.push(BindFrame::Visit {
                expr: right,
                depth: depth + 1,
            });
            work.push(BindFrame::Visit {
                expr: left,
                depth: depth + 1,
            });
        }
        Expr::Function { func, args } => {
            work.push(BindFrame::Func {
                func: *func,
                arity: args.len(),
            });
            for arg in args.iter().rev() {
                work.push(BindFrame::Visit {
                    expr: arg,
                    depth: depth + 1,
                });
            }
        }
    }
    Ok(())
}

/// Iteratively substitutes scalar parameters into `root` while preserving `axes` and universal constants.
///
/// # Errors
/// Returns [`ShaderEmitError::RecursionLimitExceeded`] if AST depth exceeds [`MAX_EVAL_DEPTH`],
/// or [`ShaderEmitError::NonFiniteLiteral`] if a bound parameter is non-finite.
pub fn bind_complex_shader_params(
    root: &Expr,
    params: &BTreeMap<String, f64>,
    axes: &[&str],
) -> Result<Expr, ShaderEmitError> {
    let mut work = vec![BindFrame::Visit {
        expr: root,
        depth: 0,
    }];
    let mut out = Vec::new();
    while let Some(frame) = work.pop() {
        match frame {
            BindFrame::Visit { expr, depth } => {
                visit_bind_node(expr, depth, params, axes, &mut work, &mut out)?;
            }
            BindFrame::Unary(op) => {
                let inner = out.pop().ok_or_else(|| {
                    ShaderEmitError::InvalidIdentifier("stack_underflow".to_string())
                })?;
                out.push(Expr::unary(op, inner));
            }
            BindFrame::Binary(op) => {
                let rhs = out.pop().ok_or_else(|| {
                    ShaderEmitError::InvalidIdentifier("stack_underflow".to_string())
                })?;
                let lhs = out.pop().ok_or_else(|| {
                    ShaderEmitError::InvalidIdentifier("stack_underflow".to_string())
                })?;
                out.push(Expr::binary(op, lhs, rhs));
            }
            BindFrame::Func { func, arity } => {
                let split = out.len().checked_sub(arity).ok_or_else(|| {
                    ShaderEmitError::InvalidIdentifier("stack_underflow".to_string())
                })?;
                let args = out.split_off(split);
                out.push(Expr::function(func, args));
            }
        }
    }
    out.pop()
        .ok_or_else(|| ShaderEmitError::InvalidIdentifier("empty_ast".to_string()))
}

/// Iteratively verifies that every variable in `root` is bound by the complex shader harness.
///
/// # Errors
/// Returns [`ShaderEmitError::NonFiniteLiteral`] on non-finite literals or
/// [`ShaderEmitError::InvalidIdentifier`] on variables outside `{z, c, t, i, pi, e, tau}`.
pub fn validate_complex_shader_vars(root: &Expr) -> Result<(), ShaderEmitError> {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            Expr::Number(v) => {
                if !v.is_finite() {
                    return Err(ShaderEmitError::NonFiniteLiteral);
                }
            }
            Expr::Variable(name) => {
                let allowed = name.eq_ignore_ascii_case("z")
                    || name.eq_ignore_ascii_case("c")
                    || name == "t"
                    || name.eq_ignore_ascii_case("pi")
                    || name.eq_ignore_ascii_case("e")
                    || name.eq_ignore_ascii_case("tau")
                    || name.eq_ignore_ascii_case("i");
                if !allowed {
                    return Err(ShaderEmitError::InvalidIdentifier(name.clone()));
                }
            }
            Expr::Unary { expr, .. } => stack.push(expr),
            Expr::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            Expr::Function { args, .. } => {
                for arg in args.iter().rev() {
                    stack.push(arg);
                }
            }
        }
    }
    Ok(())
}
