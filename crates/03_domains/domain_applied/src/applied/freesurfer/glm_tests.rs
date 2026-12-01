use super::*;
use math_commons::error::MathError;
use math_diagnostics::summarize_diagnostic;
use std::error::Error;

#[test]
#[verified_engine::verified]
fn test_glm_qr_recovers_near_collinear_beta_and_t_stat_at_eps_1e8() {
    let eps = 1e-8_f64;
    let (e2, a, b, c_val) = (2.0 * eps, 1.0 - eps, 1.0 + eps, 1.0 - 2.0 * eps);
    let rows = [
        1.0, 0.0, eps, 1.0, 0.0, -eps, 1.0, 0.0, e2, 1.0, 1.0, a, 1.0, 1.0, b, 1.0, 1.0, c_val,
    ];
    let x = DMatrix::from_row_slice(6, 3, &rows);
    let beta_true = DVector::from_column_slice(&[2.4, -0.5, 0.4]);
    let y = &x * &beta_true;

    let beta_est = estimate_beta(&x, &y).expect("QR GLM beta at eps=1e-8");
    let rel_l2 = (&beta_est - &beta_true).norm() / beta_true.norm();
    assert!(rel_l2 <= 1.7e-8, "GLM rel_l2 {rel_l2:e} > 1.7e-8");
    assert!((beta_est[2] - 0.4).abs() <= 2e-8);

    let c = DVector::from_column_slice(&[0.0, 0.0, 1.0]);
    let sigma2 = 1e-6_f64;
    let qr = GlmDesignQr::try_new(&x).expect("pre-factored QR");
    let t_free = t_statistic(&c, &beta_est, &x, sigma2).expect("finite t_statistic");
    let t_cached = qr
        .t_statistic(&c, &beta_est, sigma2)
        .expect("cached QR t_statistic");
    assert!((t_free - t_cached).abs() < 1e-13);
    assert!(t_free > 0.0 && t_free.is_finite());
}

#[test]
fn test_glm_workspace_exhaustion_maps_to_engineering_math_arena_error() {
    let x = DMatrix::from_row_slice(4, 2, &[1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0]);
    let y = DVector::from_column_slice(&[1.0, 2.0, 3.0, 4.0]);
    let c = DVector::from_column_slice(&[0.0, 1.0]);
    let mut out_beta = DVector::from_element(2, 0.0);

    let mut tiny = OwnedByteArena::with_capacity(8);
    let free_err = estimate_beta_with_workspace(&x, &y, &mut out_beta, &mut tiny)
        .expect_err("undersized workspace must fail with EngineeringError::Math");
    assert!(matches!(
        free_err,
        EngineeringError::Math(MathError::Arena(ArenaError::InsufficientBytes { .. }))
    ));
    let summary = summarize_diagnostic(&free_err);
    assert_eq!(summary.code(), Some("MEM-003"));
    assert_eq!(summary.wrapper_code(), Some("MATH-008"));
    assert_eq!(summary.error_type(), Some("EngineeringError"));
    assert!(free_err.source().and_then(Error::source).is_some());

    let qr = GlmDesignQr::try_new(&x).expect("valid design QR");
    let mut tiny_cached = OwnedByteArena::with_capacity(8);
    let cached_beta_err = qr
        .estimate_beta_with_workspace(&y, &mut out_beta, &mut tiny_cached)
        .expect_err("cached beta workspace exhaustion");
    assert!(matches!(
        cached_beta_err,
        EngineeringError::Math(MathError::Arena(ArenaError::InsufficientBytes { .. }))
    ));

    let mut tiny_contrast = OwnedByteArena::with_capacity(8);
    let contrast_err = qr
        .contrast_variance_factor_with_workspace(&c, &mut tiny_contrast)
        .expect_err("cached contrast workspace exhaustion");
    assert!(matches!(
        contrast_err,
        EngineeringError::Math(MathError::Arena(ArenaError::InsufficientBytes { .. }))
    ));
}
