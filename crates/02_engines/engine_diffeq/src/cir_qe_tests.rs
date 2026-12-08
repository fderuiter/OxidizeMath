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
