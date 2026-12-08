// [cite:supervised_calibration]
use super::*;
use verified_engine::engine::VerifiedEngine;

#[test]
#[verified_engine::verified]
fn test_ai_calibration_adapters_and_temperature_matrix() {
    let cal_logits = DVector::from_vec(vec![-3.0, -1.5, 1.5, 3.0]);
    let outcomes = [false, true, false, true];
    let (platt, calibrated) =
        fit_and_apply_platt(&cal_logits, &outcomes, &cal_logits).expect("platt adapter");
    assert!(platt.scale.is_finite());
    let report = evaluate_binary_classifier(&calibrated, &outcomes, 2, BinningStrategy::Uniform)
        .expect("binary report");
    assert!(report.brier.identity_residual() < math_commons::registry::TOLERANCE_STANDARD);

    let mc_logits = DMatrix::from_row_slice(3, 3, &[4.0, 0.5, -1.0, 0.2, 3.5, 0.1, -0.5, 0.4, 3.8]);
    let targets = [0_usize, 1, 2];
    let temp = fit_temperature_matrix(&mc_logits, &targets).expect("multiclass temp");
    assert!(temp.temperature.value() > 0.0);

    let mut ws = CalibrationWorkspace::try_with_matrix_capacity(8, 4, 16).expect("ws");
    let mut platt_out = [0.0_f64; 4];
    let _guard = crate::VERIFIED_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let ((report_ws, temp_ws), metrics) = VerifiedEngine::run_verified(|| {
        apply_platt_into(&platt, cal_logits.as_slice(), &mut platt_out).expect("platt into");
        let r = evaluate_binary_classifier_into(
            &platt_out,
            &outcomes,
            2,
            BinningStrategy::Uniform,
            &mut ws,
        )
        .expect("eval into");
        let t = fit_temperature_matrix_into(&mc_logits, &targets, &mut ws).expect("temp into");
        (r, t)
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!((report_ws.brier.brier_score - report.brier.brier_score).abs() < 1e-12);
    assert!((report_ws.roc_auc - report.roc_auc).abs() < 1e-12);
    assert!((report_ws.pr_auc - report.pr_auc).abs() < 1e-12);
    assert!((temp_ws.temperature.value() - temp.temperature.value()).abs() < 1e-12);
}
