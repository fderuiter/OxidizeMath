use super::*;
use crate::physics::quantum::hamiltonian::construct_1d_hamiltonian;

#[test]
#[verified_engine::verified]
fn test_real_symmetric_spectral_propagator_parity_and_complex_fallback() {
    let n = 24;
    let potential = DVector::from_fn(n, |i, _| {
        let x = -2.0 + i as f64 * 0.18;
        0.4 * x * x + if (7..=10).contains(&i) { 9.5 } else { 0.0 }
    });
    let h_real = construct_1d_hamiltonian(&potential, 0.18, 1.0, 1.0);
    let dt = 0.04;
    let fast_u = time_evolution_operator(&h_real, dt, 1.0);
    let ref_u = (&h_real.matrix * Complex::new(0.0, -dt)).exp();
    assert!((&fast_u.matrix - &ref_u).norm() < 1e-11);

    let identity = DMatrix::<Complex<f64>>::identity(n, n);
    let unitarity_err = (fast_u.matrix.adjoint() * &fast_u.matrix - identity).norm();
    assert!(unitarity_err < 1e-12);

    let mut h_complex = h_real.matrix.clone();
    h_complex[(0, 1)] += Complex::new(0.0, 0.35);
    h_complex[(1, 0)] -= Complex::new(0.0, 0.35);
    let op_complex = QuantumOperator::new(h_complex.clone());
    let u_complex = time_evolution_operator(&op_complex, dt, 1.0);
    let expected_complex = (h_complex * Complex::new(0.0, -dt)).exp();
    assert!((u_complex.matrix - expected_complex).norm() < 1e-12);
}

#[test]
#[verified_engine::verified]
fn test_non_square_time_evolution_operator_guarded() {
    let rect = QuantumOperator::new(DMatrix::from_element(2, 3, Complex::new(1.0, 0.0)));
    let err = try_time_evolution_operator(&rect, 0.5, 1.0).unwrap_err();
    assert_eq!(
        err,
        QuantumError::DimensionMismatch {
            context: "time_evolution_operator",
            expected: 2,
            actual: 3,
        }
    );

    let u_nan = time_evolution_operator(&rect, 0.5, 1.0);
    assert_eq!(u_nan.matrix.nrows(), 2);
    assert_eq!(u_nan.matrix.ncols(), 3);
    assert!(
        u_nan
            .matrix
            .as_slice()
            .iter()
            .all(|c| c.re.is_nan() && c.im.is_nan())
    );
}

#[cfg(not(target_arch = "wasm32"))]
mod proptest_suite {
    use super::*;
    use proptest::prelude::*;
    use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

    #[test]
    #[verified_engine::verified]
    fn proptest_quantum_propagator_unitarity_and_group_law() {
        let mut runner = TestRunner::new_with_rng(
            Config::with_cases(64),
            TestRng::deterministic_rng(RngAlgorithm::ChaCha),
        );
        let strategy = (
            -3.0f64..3.0f64,
            -3.0f64..3.0f64,
            -2.0f64..2.0f64,
            -2.0f64..2.0f64,
            0.01f64..1.5f64,
            0.01f64..1.5f64,
        );
        runner
            .run(&strategy, |(e0, e1, v_re, v_im, t1, t2)| {
                let h_mat = DMatrix::from_row_slice(
                    2,
                    2,
                    &[
                        Complex::new(e0, 0.0),
                        Complex::new(v_re, v_im),
                        Complex::new(v_re, -v_im),
                        Complex::new(e1, 0.0),
                    ],
                );
                let h = QuantumOperator::new(h_mat);
                let u1 = time_evolution_operator(&h, t1, 1.0);
                let u2 = time_evolution_operator(&h, t2, 1.0);
                let u12 = time_evolution_operator(&h, t1 + t2, 1.0);
                let id = DMatrix::<Complex<f64>>::identity(2, 2);

                prop_assert!((u1.matrix.adjoint() * &u1.matrix - &id).norm() < 1e-11);
                prop_assert!((&u1.matrix * &u2.matrix - &u12.matrix).norm() < 1e-11);

                let psi0 = QuantumState::new(DVector::from_vec(vec![
                    Complex::new(0.6, -0.2),
                    Complex::new(-0.5, 0.6),
                ]));
                let n0 = state_norm_squared(&psi0);
                let psi1 = evolve_state(&psi0, &h, t1, 1.0);
                prop_assert!((state_norm_squared(&psi1) - n0).abs() < 1e-11);
                Ok(())
            })
            .unwrap();
    }
}
