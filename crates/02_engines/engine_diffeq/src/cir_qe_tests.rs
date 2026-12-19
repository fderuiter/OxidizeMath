// [cite:engine_diffeq]
use super::*;
use crate::OxidizeRng;

#[test]
fn test_cir_exact_stepper_zero_negative_paths_feller_violating() {
    let params = CirParams::try_new(1.5, 0.04, 0.80).expect("valid CIR params");
    assert!(!params.satisfies_feller());
    assert!(params.feller_ratio() < 0.25);

    let stepper = CirExactStepper::new(params);
    let mut rng = OxidizeRng::new(202_601);
    let mut path = [0.0_f64; 256];
    let mut min_val = f64::INFINITY;
    for _ in 0..64 {
        stepper
            .try_simulate_path_into(0.04, 1.0 / 252.0, &mut rng, &mut path)
            .expect("exact CIR path");
        for &v in &path {
            assert!(v.is_finite() && v >= 0.0);
            if v < min_val {
                min_val = v;
            }
        }
    }
    assert!(min_val >= 0.0);
}

#[test]
fn test_cir_exact_stepper_matches_analytical_mean() {
    let params = CirParams::try_new(2.0, 0.05, 0.25).expect("valid CIR");
    let stepper = CirExactStepper::new(params);
    let v0 = 0.12;
    let dt = 0.5;
    let expected_mean = params.theta + (v0 - params.theta) * (-params.kappa * dt).exp();
    let mut rng = OxidizeRng::new(42);
    let n = 4000;
    let mut sum = 0.0;
    for _ in 0..n {
        let v1 = stepper.try_step(v0, dt, &mut rng).expect("step");
        assert!(v1 >= 0.0 && v1.is_finite());
        sum += v1;
    }
    let sample_mean = sum / (n as f64);
    assert!((sample_mean - expected_mean).abs() < 0.004);
}

#[test]
fn test_andersen_qe_zero_negative_variances_feller_violating() {
    let cir = CirParams::try_new(1.2, 0.04, 0.90).expect("valid Feller-violating CIR");
    assert!(!cir.satisfies_feller());
    let qe_params = AndersenQeParams::try_new(cir, 0.03, 0.0, -0.70, DEFAULT_QE_PSI_CRITICAL)
        .expect("valid QE params");
    let stepper = AndersenQeStepper::new(qe_params);
    let mut rng = OxidizeRng::new(777);
    let mut negative_count = 0usize;
    for _ in 0..200 {
        let mut st = HestonState {
            log_spot: 100.0_f64.ln(),
            variance: 0.04,
        };
        for _ in 0..100 {
            st = stepper.try_step(st, 0.01, &mut rng).expect("QE step");
            assert!(st.log_spot.is_finite());
            if st.variance < 0.0 {
                negative_count += 1;
            }
        }
    }
    assert_eq!(negative_count, 0);
}

#[test]
fn test_cir_and_qe_parameter_validation() {
    assert!(CirParams::try_new(-1.0, 0.04, 0.2).is_err());
    assert!(CirParams::try_new(1.0, -0.01, 0.2).is_err());
    assert!(CirParams::try_new(1.0, 0.04, -0.2).is_err());
    let cir = CirParams::try_new(1.0, 0.04, 0.2).expect("valid");
    assert!(AndersenQeParams::try_new(cir, 0.03, 0.0, 1.5, 1.5).is_err());
    assert!(AndersenQeParams::try_new(cir, 0.03, 0.0, -0.5, 0.5).is_err());
    let stepper = CirExactStepper::new(cir);
    let mut rng = OxidizeRng::new(1);
    assert!(stepper.try_step(-0.01, 0.01, &mut rng).is_err());
    assert!(stepper.try_step(0.04, -0.01, &mut rng).is_err());
}

#[cfg(feature = "std")]
#[test]
fn test_cir_and_qe_zero_allocation_verified() {
    let cir = CirParams::try_new(1.5, 0.04, 0.65).expect("valid");
    let cir_stepper = CirExactStepper::new(cir);
    let qe_params = AndersenQeParams::try_new(cir, 0.04, 0.0, -0.7, 1.5).expect("valid");
    let qe_stepper = AndersenQeStepper::new(qe_params);
    let mut rng = OxidizeRng::new(99);
    let mut path = [0.0_f64; 64];

    let (_, metrics) = verified_engine::engine::VerifiedEngine::run_verified(|| {
        cir_stepper
            .try_simulate_path_into(0.04, 0.01, &mut rng, &mut path)
            .expect("CIR path");
        let mut st = HestonState {
            log_spot: 0.0,
            variance: 0.04,
        };
        for _ in 0..64 {
            st = qe_stepper.try_step(st, 0.01, &mut rng).expect("QE step");
        }
        st
    });
    assert_eq!(metrics.heap_allocations, 0);
}

fn cir_exact_mean_var(params: CirParams, v0: f64, dt: f64) -> (f64, f64) {
    let e = (-params.kappa * dt).exp();
    let one_m_e = -(-params.kappa * dt).exp_m1();
    let mean = params.theta + (v0 - params.theta) * e;
    let xi2 = params.xi * params.xi;
    let var = (v0 * xi2 * e / params.kappa) * one_m_e
        + (params.theta * xi2 / (2.0 * params.kappa)) * one_m_e * one_m_e;
    (mean, var)
}

fn sample_mean_var(stepper: CirExactStepper, v0: f64, dt: f64, n: usize, seed: u64) -> (f64, f64) {
    let mut rng = OxidizeRng::new(seed);
    let mut mean = 0.0;
    let mut m2 = 0.0;
    for i in 1..=n {
        let v1 = stepper.try_step(v0, dt, &mut rng).expect("valid CIR step");
        assert!(
            v1.is_finite() && v1 >= 0.0,
            "non-finite or negative v1={v1}"
        );
        let delta = v1 - mean;
        mean += delta / (i as f64);
        let delta2 = v1 - mean;
        m2 += delta * delta2;
    }
    (mean, m2 / ((n - 1) as f64))
}

#[test]
fn test_cir_exact_small_dt_and_xi_exceeds_u64_max_lambda() {
    // df > 1.0 regime with tiny xi and dt -> lambda = v0 * e^(-k*dt) / (2c) >> u64::MAX (~1.84e19)
    let params_gt1 = CirParams::try_new(2.0, 0.05, 1.0e-8).expect("valid CIR");
    let stepper_gt1 = CirExactStepper::new(params_gt1);
    let v0 = 0.04;
    let dt = 1.0e-6;
    let (exp_m, exp_v) = cir_exact_mean_var(params_gt1, v0, dt);
    let (emp_m, emp_v) = sample_mean_var(stepper_gt1, v0, dt, 4000, 10_001);
    assert!((emp_m - exp_m).abs() < 1.0e-12);
    assert!((emp_v - exp_v).abs() <= 0.12 * exp_v + 1.0e-30);

    // df <= 1.0 regime with tiny dt -> lambda >> u64::MAX (~1.84e19), triggers variance-space fallback
    let params_le1 = CirParams::try_new(1.0, 0.01, 0.5).expect("valid Feller-violating CIR");
    assert!(4.0 * params_le1.kappa * params_le1.theta / (params_le1.xi * params_le1.xi) <= 1.0);
    let stepper_le1 = CirExactStepper::new(params_le1);
    let dt_tiny = 1.0e-22;
    let (exp_m2, exp_v2) = cir_exact_mean_var(params_le1, 0.04, dt_tiny);
    let (emp_m2, emp_v2) = sample_mean_var(stepper_le1, 0.04, dt_tiny, 4000, 10_002);
    assert!((emp_m2 - exp_m2).abs() < 5.0 * exp_v2.sqrt());
    assert!((emp_v2 - exp_v2).abs() <= 0.12 * exp_v2 + 1.0e-30);
}

#[test]
fn test_cir_exact_daily_step_lambda_near_224_moments() {
    // kappa=2.0, theta=0.04, xi=0.30, v0=0.04, dt=1/252 => df=3.556, lambda ~= 222.2
    let params = CirParams::try_new(2.0, 0.04, 0.30).expect("valid CIR");
    let stepper = CirExactStepper::new(params);
    let v0 = 0.04;
    let dt = 1.0 / 252.0;
    let (exp_m, exp_v) = cir_exact_mean_var(params, v0, dt);
    let (emp_m, emp_v) = sample_mean_var(stepper, v0, dt, 16_000, 20_260);
    assert!((emp_m - exp_m).abs() < 4.0 * (exp_v / 16_000.0).sqrt());
    assert!((emp_v - exp_v).abs() / exp_v < 0.08);
}

#[test]
fn test_cir_exact_feller_violating_ptrs_and_knuth_moments() {
    // df = 4 * 1.0 * 0.04 / 0.64 = 0.25 <= 1.0
    let params = CirParams::try_new(1.0, 0.04, 0.80).expect("valid Feller-violating CIR");
    let stepper = CirExactStepper::new(params);

    // PTRS regime: lambda ~= 1.0 / (2 * 0.64 * (1/252) / 4) ~= 31.5 > 10.0
    let (exp_m1, exp_v1) = cir_exact_mean_var(params, 0.04, 1.0 / 252.0);
    let (emp_m1, emp_v1) = sample_mean_var(stepper, 0.04, 1.0 / 252.0, 16_000, 30_001);
    assert!((emp_m1 - exp_m1).abs() < 4.0 * (exp_v1 / 16_000.0).sqrt());
    assert!((emp_v1 - exp_v1).abs() / exp_v1 < 0.10);

    // Knuth regime: dt = 0.5 => lambda ~= 0.31 <= 10.0
    let (exp_m2, exp_v2) = cir_exact_mean_var(params, 0.04, 0.5);
    let (emp_m2, emp_v2) = sample_mean_var(stepper, 0.04, 0.5, 16_000, 30_002);
    assert!((emp_m2 - exp_m2).abs() < 4.0 * (exp_v2 / 16_000.0).sqrt());
    assert!((emp_v2 - exp_v2).abs() / exp_v2 < 0.12);
}

#[test]
fn test_cir_exact_edge_regimes_finite_non_negative() {
    let mut rng = OxidizeRng::new(40_001);
    let cases = [
        (
            CirParams::try_new(1.0, 0.25, 1.0).expect("df == 1.0"),
            0.04,
            0.01,
        ),
        (
            CirParams::try_new(1.0, 0.25 + 1.0e-12, 1.0).expect("df > 1.0"),
            0.04,
            0.01,
        ),
        (
            CirParams::try_new(1.0, 0.25 - 1.0e-12, 1.0).expect("df < 1.0"),
            0.04,
            0.01,
        ),
        (
            CirParams::try_new(1.0, 0.0, 0.5).expect("df == 0.0"),
            0.0,
            0.1,
        ),
        (
            CirParams::try_new(1.0, 0.0, 0.5).expect("df == 0.0"),
            0.04,
            0.1,
        ),
        (
            CirParams::try_new(1.0, 0.04, 0.5).expect("v0 == 0"),
            0.0,
            0.1,
        ),
        (
            CirParams::try_new(1.0, 0.04, 0.5).expect("dt == 0"),
            0.04,
            0.0,
        ),
        (
            CirParams::try_new(1.0, 0.04, 1.0e-200).expect("tiny xi"),
            0.04,
            0.1,
        ),
        (
            CirParams::try_new(1.0, 0.04, 0.5).expect("tiny dt"),
            0.04,
            1.0e-320,
        ),
    ];
    for (params, v0, dt) in cases {
        let stepper = CirExactStepper::new(params);
        for _ in 0..32 {
            let v1 = stepper.try_step(v0, dt, &mut rng).expect("valid edge step");
            assert!(v1.is_finite() && v1 >= 0.0, "invalid edge output v1={v1}");
        }
    }
}
