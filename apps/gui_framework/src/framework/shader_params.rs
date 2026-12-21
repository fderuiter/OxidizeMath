//! Thin GUI compatibility shim delegating complex shader parameter binding to `math_commons::ast::shader_params`.

use std::collections::BTreeMap;

use crate::math_commons::ast::Expr;

/// Iteratively replaces scalar parameter identifiers with numeric literals in `expr`.
#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn bind_complex_shader_params(
    expr: &Expr,
    params: &BTreeMap<String, f64>,
    runtime_vars: &[&str],
) -> Result<Expr, String> {
    crate::math_commons::ast::shader_params::bind_complex_shader_params(expr, params, runtime_vars)
        .map_err(|e| e.to_string())
}

/// Verifies that every remaining variable in `expr` is one of `z`, `c`, `t`, `i`, `pi`, or `e`.
#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn validate_complex_shader_vars(expr: &Expr) -> Result<(), String> {
    crate::math_commons::ast::shader_params::validate_complex_shader_vars(expr)
        .map_err(|e| e.to_string())
}
