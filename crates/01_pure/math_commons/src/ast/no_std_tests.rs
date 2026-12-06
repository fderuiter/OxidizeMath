//! `#![no_std]` + `alloc` AST and uppercase symbol precedence tests.
// [cite:math_commons]

use super::*;

#[test]
fn test_uppercase_parameters_export_without_hijack_no_std_alloc() {
    let expr = parse("a * exp(-x / T)").expect("parse Arrhenius/Boltzmann decay");
    let params = [("a", 2.0), ("T", 300.0)];

    let rust_fn = expr
        .to_rust_fn_with_param_slice("decay", &["x"], &params)
        .expect("to_rust_fn with T=300");
    assert_eq!(
        rust_fn,
        "pub fn decay(x: f64) -> f64 {\n    2.0_f64 * (-x / 300.0_f64).exp()\n}"
    );

    let rust_expr = expr
        .to_rust_expr_with_vars_and_param_slice(&["x"], &params)
        .expect("to_rust_expr_with_vars with T=300");
    assert_eq!(rust_expr, "2.0_f64 * (-x / 300.0_f64).exp()");

    let py_vars = expr
        .to_python_expr_with_vars_and_param_slice(&["x"], &params)
        .expect("to_python_expr_with_vars with T=300");
    assert_eq!(py_vars, "2.0 * np.exp(-x / 300.0)");

    let py_default = expr
        .to_python_expr_with_param_slice(&params)
        .expect("to_python_expr with T=300");
    assert_eq!(py_default, "2.0 * np.exp(-x / 300.0)");

    let latex = expr
        .to_latex_with_param_slice(&params)
        .expect("to_latex_with_param_slice with T=300");
    assert_eq!(latex, r"2 \cdot \exp\left(\frac{-x}{300}\right)");
}

#[test]
fn test_all_uppercase_txyz_parameters_and_compiled_case_sensitivity() {
    let expr = parse("(x - X) / T + (y - Y) * Z").expect("parse mixed case axes and params");
    let params = [("T", 300.0), ("X", 1.5), ("Y", -2.0), ("Z", 4.0)];

    let compiled = CompiledExpr::compile_with_vars(&expr, &["x", "y"]).expect("compile_with_vars");
    assert_eq!(compiled.axis_count(), 2);
    assert_eq!(compiled.param_names(), &["X", "T", "Y", "Z"]);
    let val = compiled.eval_2d(3.5, 1.0, &[1.5, 2.0, -2.0, 4.0]);
    // (3.5 - 1.5)/2.0 + (1.0 - -2.0)*4.0 = 1.0 + 12.0 = 13.0
    assert!(libm::fabs(val - 13.0) < 1e-12);

    let rust_code = expr
        .to_rust_expr_with_vars_and_param_slice(&["x", "y"], &params)
        .expect("rust export with T, X, Y, Z");
    assert!(rust_code.contains("300.0_f64") && rust_code.contains("1.5_f64"));

    let py_code = expr
        .to_python_expr_with_vars_and_param_slice(&["x", "y"], &params)
        .expect("python export with T, X, Y, Z");
    assert!(py_code.contains("300.0") && py_code.contains("(-2.0)"));

    let latex = expr
        .to_latex_with_param_slice(&params)
        .expect("latex export with T, X, Y, Z");
    assert!(latex.contains("300") && latex.contains("1.5") && latex.contains("4"));

    let slice_eval = expr
        .eval_slice_vars(&[
            ("x", 3.5),
            ("y", 1.0),
            ("T", 2.0),
            ("X", 1.5),
            ("Y", -2.0),
            ("Z", 4.0),
        ])
        .expect("eval_slice_vars");
    assert!(libm::fabs(slice_eval - 13.0) < 1e-12);
}
