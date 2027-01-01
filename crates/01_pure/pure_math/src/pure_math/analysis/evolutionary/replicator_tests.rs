// [cite:pure_math]
use super::*;
use verified_engine::engine::VerifiedEngine;

#[test]
#[verified_engine::verified]
fn test_rock_paper_scissors() {
    let payoff = DMatrix::from_row_slice(3, 3, &[0.0, -1.0, 1.0, 1.0, 0.0, -1.0, -1.0, 1.0, 0.0]);
    let system = ReplicatorDynamics::new(payoff).unwrap();

    let equilibrium = DVector::from_vec(vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]);
    let deriv = system.derivative(&equilibrium);
    assert!(deriv.norm() < math_commons::registry::TOLERANCE_STANDARD);

    let init = DVector::from_vec(vec![0.4, 0.3, 0.3]);
    let trajectory = system.simulate(init, 10.0, 0.01);
    let last_state = &trajectory.last().unwrap().1;
    assert!((last_state.sum() - 1.0).abs() < math_commons::registry::TOLERANCE_FAST);
}

#[test]
#[verified_engine::verified]
fn test_non_linear_fitness() {
    struct QuadraticFitness;
    impl FitnessStrategy for QuadraticFitness {
        #[verified_engine::verified]
        fn fitness(&self, x: &DVector<f64>, out: &mut DVector<f64>) {
            out.copy_from(x);
        }
    }

    let system = ReplicatorDynamics::new_with_fitness(QuadraticFitness);
    let init = DVector::from_vec(vec![0.8, 0.2]);
    let deriv = system.derivative(&init);
    assert!((deriv[0] - 0.096).abs() < math_commons::registry::TOLERANCE_FAST);
    assert!((deriv[1] - -0.096).abs() < math_commons::registry::TOLERANCE_FAST);
}

#[test]
#[verified_engine::verified]
fn test_simulate_guards_zero_dt_and_extreme_step_counts() {
    let payoff = DMatrix::from_row_slice(2, 2, &[-1.0, 2.0, 0.0, 1.0]);
    let system = ReplicatorDynamics::new(payoff).unwrap();
    let init = DVector::from_vec(vec![0.25, 0.75]);

    for (horizon, dt) in [
        (20.0, 0.0),
        (20.0, -0.05),
        (20.0, f64::NAN),
        (20.0, f64::INFINITY),
        (0.0, 0.05),
        (-10.0, 0.05),
        (f64::NAN, 0.05),
        (f64::INFINITY, 0.05),
    ] {
        let traj = system.simulate(init.clone(), horizon, dt);
        assert_eq!(traj.len(), 1);
        assert_eq!(traj[0].0, 0.0);
        assert_eq!(traj[0].1, init);
    }

    let capped = system.simulate(init.clone(), 20.0, 1e-12);
    assert_eq!(capped.len(), MAX_REPLICATOR_STEPS + 1);
    let last = &capped.last().unwrap().1;
    assert!(last.iter().all(|v| v.is_finite()));

    assert!(matches!(
        system.try_simulate(init.clone(), 20.0, 0.0),
        Err(GameTheoryError::InvalidParameter { ref name, .. }) if name == "dt"
    ));
    assert!(matches!(
        system.try_simulate(init.clone(), 20.0, -0.01),
        Err(GameTheoryError::InvalidParameter { ref name, .. }) if name == "dt"
    ));
    assert!(matches!(
        system.try_simulate(init.clone(), 20.0, f64::NAN),
        Err(GameTheoryError::InvalidParameter { ref name, .. }) if name == "dt"
    ));
    assert!(matches!(
        system.try_simulate(init.clone(), 0.0, 0.05),
        Err(GameTheoryError::InvalidParameter { ref name, .. }) if name == "time_horizon"
    ));
    assert!(matches!(
        system.try_simulate(init.clone(), 20.0, 1e-9),
        Err(GameTheoryError::InvalidParameter { ref name, .. }) if name == "steps"
    ));
    let valid = system.try_simulate(init, 2.0, 0.05).unwrap();
    assert_eq!(valid.len(), 41);
}

#[test]
#[verified_engine::verified]
fn test_derivative_in_place_matches_derivative_and_zero_alloc() {
    let size = 10;
    let mut data = Vec::with_capacity(size * size);
    for i in 0..size {
        for j in 0..size {
            data.push((i as f64 * std::f64::consts::PI + j as f64 * std::f64::consts::E).sin());
        }
    }
    let payoff = DMatrix::from_row_slice(size, size, &data);
    let system = ReplicatorDynamics::new(payoff).unwrap();
    let state = DVector::from_element(size, 1.0 / size as f64);

    let expected = system.derivative(&state);
    let mut out = DVector::from_element(size, 99.0);
    let (_, _) = VerifiedEngine::run_verified(|| {
        system.derivative_in_place(&state, &mut out);
    });
    assert_eq!(out.as_slice(), expected.as_slice());
}

#[test]
#[verified_engine::verified]
fn test_matrix_payoff_fitness_matches_mul_to_across_sizes() {
    for n in 0..=65 {
        let mut data = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                data.push(((i * 31 + j * 17) as f64 * 0.13).sin());
            }
        }
        let matrix = DMatrix::from_row_slice(n, n, &data);
        let payoff = MatrixPayoff::new(matrix.clone()).unwrap();
        let x = DVector::from_vec(
            (0..n)
                .map(|i| (i as f64 + 1.0) / (n.max(1) as f64))
                .collect(),
        );
        let mut actual = DVector::from_element(n, f64::NAN);
        let mut expected = DVector::from_element(n, f64::NAN);

        let (_, _) = VerifiedEngine::run_verified(|| {
            payoff.fitness(&x, &mut actual);
        });
        matrix.mul_to(&x, &mut expected);
        assert_eq!(
            actual.as_slice(),
            expected.as_slice(),
            "fitness mismatch at n={n}"
        );
    }
}

#[test]
#[verified_engine::verified]
fn test_simulate_flat_with_strategy_matches_simulate_with_strategy() {
    let payoff = DMatrix::from_row_slice(3, 3, &[0.0, -1.0, 1.0, 1.0, 0.0, -1.0, -1.0, 1.0, 0.0]);
    let system = ReplicatorDynamics::new(payoff).unwrap();
    // Slightly unnormalized initial state triggers simplex renormalization during stepping.
    let init = DVector::from_vec(vec![0.42, 0.31, 0.30]);
    let n = init.len();

    let mut solver_vec = RungeKutta4::new(&init);
    let mut solver_flat = RungeKutta4::new(&init);
    let expected = system.simulate_with_strategy(init.clone(), 5.0, 0.05, &mut solver_vec);
    let (times, states) =
        system.simulate_flat_with_strategy(init.clone(), 5.0, 0.05, &mut solver_flat);

    assert_eq!(times.len(), expected.len());
    assert_eq!(states.len(), expected.len() * n);
    for (k, (exp_t, exp_x)) in expected.iter().enumerate() {
        assert_eq!(times[k].to_bits(), exp_t.to_bits());
        let flat_x = &states[k * n..(k + 1) * n];
        for (a, b) in flat_x.iter().zip(exp_x.as_slice().iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    // Invalid dt/horizon clamps to 0 steps.
    let (bad_t, bad_s) =
        system.simulate_flat_with_strategy(init.clone(), 5.0, 0.0, &mut solver_flat);
    assert_eq!(bad_t, vec![0.0]);
    assert_eq!(bad_s, init.as_slice());

    // Extreme step count caps at MAX_REPLICATOR_STEPS.
    let (cap_t, cap_s) =
        system.simulate_flat_with_strategy(init.clone(), 20.0, 1e-12, &mut solver_flat);
    assert_eq!(cap_t.len(), MAX_REPLICATOR_STEPS + 1);
    assert_eq!(cap_s.len(), (MAX_REPLICATOR_STEPS + 1) * n);
}

#[test]
#[should_panic(expected = "MatrixPayoff::fitness expected state length")]
fn test_matrix_payoff_fitness_panics_on_state_mismatch() {
    let payoff = MatrixPayoff::new(DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0])).unwrap();
    let x = DVector::from_vec(vec![0.5, 0.25, 0.25]);
    let mut out = DVector::zeros(2);
    payoff.fitness(&x, &mut out);
}

#[test]
#[should_panic(expected = "ReplicatorDynamics::derivative_in_place expected matching lengths")]
fn test_derivative_in_place_panics_on_length_mismatch() {
    let payoff = DMatrix::from_row_slice(2, 2, &[1.0, 0.0, 0.0, 1.0]);
    let system = ReplicatorDynamics::new(payoff).unwrap();
    let x = DVector::from_vec(vec![0.5, 0.5]);
    let mut out = DVector::zeros(3);
    system.derivative_in_place(&x, &mut out);
}

#[test]
#[verified_engine::verified]
fn test_try_fitness_and_try_simulate_flat_with_strategy_validation() {
    let payoff_mat = DMatrix::from_row_slice(2, 2, &[1.0, -1.0, 0.5, 2.0]);
    let payoff = MatrixPayoff::new(payoff_mat.clone()).unwrap();
    let x = DVector::from_vec(vec![0.4, 0.6]);
    let mut out = DVector::zeros(2);
    assert!(payoff.try_fitness(&x, &mut out).is_ok());
    assert!(matches!(
        payoff.try_fitness(&DVector::zeros(3), &mut out),
        Err(GameTheoryError::InvalidParameter { ref name, .. }) if name == "x_len"
    ));
    assert!(matches!(
        payoff.try_fitness(&x, &mut DVector::zeros(3)),
        Err(GameTheoryError::InvalidParameter { ref name, .. }) if name == "out_len"
    ));

    let system = ReplicatorDynamics::new(payoff_mat).unwrap();
    let mut solver = RungeKutta4::new(&x);
    assert!(matches!(
        system.try_simulate_flat_with_strategy(x.clone(), 1.0, 0.0, &mut solver),
        Err(GameTheoryError::InvalidParameter { ref name, .. }) if name == "dt"
    ));
    let (times, states) = system
        .try_simulate_flat_with_strategy(x, 1.0, 0.1, &mut solver)
        .unwrap();
    assert_eq!(times.len(), 11);
    assert_eq!(states.len(), 22);
}

#[test]
#[verified_engine::verified]
fn test_edge_sizes_signed_non_uniform_parity_and_zero_alloc() {
    for n in [1, 2, 3, 4, 5, 10, 64] {
        let mut data = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                let sign = if (i + j) % 2 == 0 { 1.0 } else { -1.0 };
                let scale = 1.0 + ((i * 7 + j * 3) % 5) as f64;
                data.push(sign * scale * (i as f64 * 1.37 - j as f64 * 0.91).sin());
            }
        }
        let matrix = DMatrix::from_row_slice(n, n, &data);
        let payoff = MatrixPayoff::new(matrix.clone()).unwrap();
        let x = DVector::from_vec(
            (0..n)
                .map(|i| {
                    let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
                    sign * (0.125 + ((i * 5 + 1) % 7) as f64 * 0.37)
                })
                .collect(),
        );
        let mut actual_fit = DVector::from_element(n, f64::NAN);
        let mut expected_fit = DVector::from_element(n, f64::NAN);

        let (_, _) = VerifiedEngine::run_verified(|| {
            payoff.fitness(&x, &mut actual_fit);
        });
        matrix.mul_to(&x, &mut expected_fit);
        for (a, e) in actual_fit.as_slice().iter().zip(expected_fit.as_slice()) {
            assert_eq!(a.to_bits(), e.to_bits(), "bit-exact mismatch at n={n}");
        }

        let mut try_fit = DVector::from_element(n, f64::NAN);
        payoff.try_fitness(&x, &mut try_fit).unwrap();
        assert_eq!(try_fit.as_slice(), expected_fit.as_slice());

        let system = ReplicatorDynamics::new(matrix).unwrap();
        let expected_deriv = system.derivative(&x);
        let mut actual_deriv = DVector::from_element(n, f64::NAN);
        let (_, _) = VerifiedEngine::run_verified(|| {
            system.derivative_in_place(&x, &mut actual_deriv);
        });
        assert_eq!(actual_deriv.as_slice(), expected_deriv.as_slice());

        let ref_avg: f64 = x
            .as_slice()
            .iter()
            .zip(expected_fit.as_slice())
            .map(|(&xi, &fi)| xi * fi)
            .sum();
        for (i, (&xi, &fi)) in x.as_slice().iter().zip(expected_fit.as_slice()).enumerate() {
            let ref_d = xi * (fi - ref_avg);
            assert!(
                (actual_deriv[i] - ref_d).abs() < math_commons::registry::TOLERANCE_STANDARD,
                "derivative mismatch at n={n}, i={i}: actual={}, ref={ref_d}",
                actual_deriv[i]
            );
        }
    }
}
