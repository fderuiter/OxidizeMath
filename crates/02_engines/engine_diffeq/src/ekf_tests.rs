// [cite:engine_diffeq]
use super::*;

#[test]
#[verified_engine::verified]
fn test_fast_ekf_diffuse_spd_prior_preserves_symmetry_and_psd() {
    let mut ekf = FastEkf::new([0.0, 0.0], [1.0, 1.0]);
    ekf.cov = [[2.0e15, 1.0e15], [1.0e15, 1.0e15]];

    ekf.update_unit_obs(0, 10.0, 1.0);
    assert_eq!(ekf.cov[0][1].to_bits(), ekf.cov[1][0].to_bits());
    assert!(ekf.cov[0][0].is_finite() && ekf.cov[0][0] > 0.0);
    assert!(ekf.cov[1][1].is_finite() && ekf.cov[1][1] > 0.0);
    let det1 = ekf.cov[0][0] * ekf.cov[1][1] - ekf.cov[0][1] * ekf.cov[1][0];
    assert!(
        det1 > 0.0,
        "expected SPD covariance after first update, det={det1}"
    );
    assert!((ekf.cov[0][0] - 1.0).abs() < 1.0e-6);

    let prev_x0 = ekf.state[0];
    ekf.update_unit_obs(0, 14.0, 1.0);
    assert!(ekf.state[0] > prev_x0);
    assert_eq!(ekf.cov[0][1].to_bits(), ekf.cov[1][0].to_bits());
    let det2 = ekf.cov[0][0] * ekf.cov[1][1] - ekf.cov[0][1] * ekf.cov[1][0];
    assert!(
        det2 > 0.0,
        "expected SPD covariance after second update, det={det2}"
    );
}

#[test]
#[verified_engine::verified]
fn test_fast_ekf_non_finite_inputs_are_no_op() {
    let mut ekf = FastEkf::new([1.25, -0.5], [2.0, 3.0]);
    ekf.cov = [[2.0, 0.4], [0.4, 3.0]];
    let snap = ekf;

    for bad_z in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        ekf.update_unit_obs(0, bad_z, 0.1);
        assert_eq!(ekf, snap);
    }
    for bad_r in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        ekf.update_unit_obs(0, 2.0, bad_r);
        assert_eq!(ekf, snap);
    }
    let mut bad_cov = snap;
    bad_cov.cov[0][0] = f64::INFINITY;
    let bad_snap = bad_cov;
    bad_cov.update_unit_obs(0, 2.0, 0.1);
    assert_eq!(bad_cov, bad_snap);
}

#[test]
#[verified_engine::verified]
fn test_fast_ekf_zero_and_negative_finite_r_var_clamp_to_floor() {
    let mut ekf_zero = FastEkf::new([0.0, 1.0], [1.0, 0.5]);
    let mut ekf_floor = ekf_zero;
    let mut ekf_neg = ekf_zero;

    ekf_zero.update_unit_obs(0, 2.5, 0.0);
    ekf_floor.update_unit_obs(0, 2.5, MIN_MEASUREMENT_VARIANCE);
    ekf_neg.update_unit_obs(0, 2.5, -5.0);

    assert_eq!(ekf_zero, ekf_floor);
    assert_eq!(ekf_neg, ekf_floor);
    assert!(ekf_zero.state[0].is_finite());
    assert!((ekf_zero.state[0] - 2.5).abs() < 1.0e-6);
    assert!(ekf_zero.cov[0][0] >= MIN_COV_DIAG);
}

#[cfg(feature = "std")]
#[test]
fn test_fast_ekf_update_zero_allocation_verified() {
    let mut ekf = FastEkf::new([0.0, 1.0], [1.0e12, 1.0e12]);
    let (_, metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
        for k in 1..=32 {
            ekf.predict_rk4(0.05, &[1.0e-4, 1.0e-4], |x| {
                ([x[1], -x[0]], [[0.0, 1.0], [-1.0, 0.0]])
            });
            ekf.update_unit_obs(0, 0.05 * f64::from(k), 1.0e-2);
        }
        ekf.state[0]
    });
    assert_eq!(metrics.heap_allocations, 0);
    assert!(ekf.state[0].is_finite());
}
