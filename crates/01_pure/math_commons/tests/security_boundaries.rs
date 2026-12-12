//! Tier 5 numerical boundary and zero-allocation security suite for `math_commons`.

use math_commons::ast::{CompiledExpr, parse};
use math_commons::quadrature::try_gauss_kronrod_15;
use math_commons::special_functions::{gamma_function, ln_gamma};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_quadrature_and_ast_reject_nan_inf_and_invalid_bounds() {
    assert!(try_gauss_kronrod_15(|x| x * x, f64::NAN, 1.0, 1e-8).is_err());
    assert!(try_gauss_kronrod_15(|x| x * x, 0.0, f64::INFINITY, 1e-8).is_err());
    assert!(try_gauss_kronrod_15(|x| x * x, 0.0, 1.0, -1.0).is_err());

    assert!(parse("").is_err());
    assert!(parse("1 + * 2").is_err());
    let expr = parse("x / 0.0").expect("parse x / 0.0");
    let compiled = CompiledExpr::compile(&expr).expect("compile x / 0.0");
    assert!(!compiled.eval_1d(1.0, &[]).is_finite());
}

#[test]
#[verified_engine::verified]
fn security_special_functions_and_quadrature_zero_alloc_subnormal() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());
    let expr = parse("x * x + 1.0").expect("parse x^2 + 1");
    let compiled = CompiledExpr::compile(&expr).expect("compile x^2 + 1");

    let ((integral, g_val, lg_val, ast_val), _) = VerifiedEngine::run_verified(|| {
        let q =
            try_gauss_kronrod_15(|x| x * x + sub, 0.0, 1.0, 1e-10).expect("valid GK15 quadrature");
        let g = gamma_function(1.0 + sub);
        let lg = ln_gamma(2.0 + sub);
        let v = compiled.eval_1d(sub, &[]);
        (q.integral, g, lg, v)
    });

    assert!(integral.is_finite() && (integral - (1.0 / 3.0)).abs() < 1e-9);
    assert!(g_val.is_finite() && (g_val - 1.0).abs() < 1e-9);
    assert!(lg_val.is_finite() && lg_val.abs() < 1e-9);
    assert!(ast_val.is_finite() && (ast_val - 1.0).abs() <= f64::EPSILON);
}
