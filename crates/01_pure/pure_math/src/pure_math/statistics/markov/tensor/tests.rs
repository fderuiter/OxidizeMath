use super::*;
use approx::assert_relative_eq;

#[test]
#[verified_engine::verified]
fn test_time_index() {
    let t = TimeIndex::new(10.0).unwrap();
    assert_eq!(t.value(), 10.0);

    // Invalid time
    assert!(TimeIndex::new(f64::NAN).is_err());
    assert!(TimeIndex::new(f64::INFINITY).is_err());
}

#[test]
#[verified_engine::verified]
fn test_tensor_creation() {
    let min_t = TimeIndex::new(0.0).unwrap();
    let max_t = TimeIndex::new(24.0).unwrap();
    let tensor = TransitionTensor::new(2, min_t, max_t);

    assert_eq!(tensor.num_states(), 2);
    assert_eq!(tensor.time_range(), (0.0, 24.0));
    assert_eq!(tensor.num_time_slices(), 0);
}

#[test]
#[verified_engine::verified]
fn test_add_time_slice() {
    let min_t = TimeIndex::new(0.0).unwrap();
    let max_t = TimeIndex::new(24.0).unwrap();
    let mut tensor = TransitionTensor::new(2, min_t, max_t);

    let p = DMatrix::from_row_slice(2, 2, &[0.7, 0.3, 0.4, 0.6]);
    let t = TimeIndex::new(12.0).unwrap();

    tensor.add_time_slice(t, p).unwrap();
    assert_eq!(tensor.num_time_slices(), 1);
}

#[test]
#[verified_engine::verified]
fn test_exact_time_lookup() {
    let min_t = TimeIndex::new(0.0).unwrap();
    let max_t = TimeIndex::new(24.0).unwrap();
    let mut tensor = TransitionTensor::new(2, min_t, max_t);

    let p = DMatrix::from_row_slice(2, 2, &[0.7, 0.3, 0.4, 0.6]);
    let t = TimeIndex::new(12.0).unwrap();

    tensor.add_time_slice(t, p.clone()).unwrap();

    let retrieved = tensor.transition_matrix_at(t).unwrap();
    for i in 0..2 {
        for j in 0..2 {
            assert_relative_eq!(retrieved[(i, j)], p[(i, j)]);
        }
    }
}

#[test]
#[verified_engine::verified]
fn test_interpolation() {
    let min_t = TimeIndex::new(0.0).unwrap();
    let max_t = TimeIndex::new(24.0).unwrap();
    let mut tensor = TransitionTensor::new(2, min_t, max_t);

    // Add two time slices
    let p1 = DMatrix::from_row_slice(2, 2, &[0.8, 0.2, 0.3, 0.7]);
    let t1 = TimeIndex::new(0.0).unwrap();
    tensor.add_time_slice(t1, p1.clone()).unwrap();

    let p2 = DMatrix::from_row_slice(2, 2, &[0.6, 0.4, 0.5, 0.5]);
    let t2 = TimeIndex::new(24.0).unwrap();
    tensor.add_time_slice(t2, p2.clone()).unwrap();

    // Query at midpoint (should be average)
    let t_mid = TimeIndex::new(12.0).unwrap();
    let p_mid = tensor.transition_matrix_at(t_mid).unwrap();

    assert_relative_eq!(
        p_mid[(0, 0)],
        0.7,
        epsilon = math_commons::registry::TOLERANCE_HIGH
    ); // (0.8 + 0.6) / 2
    assert_relative_eq!(
        p_mid[(0, 1)],
        0.3,
        epsilon = math_commons::registry::TOLERANCE_HIGH
    ); // (0.2 + 0.4) / 2
    assert_relative_eq!(
        p_mid[(1, 0)],
        0.4,
        epsilon = math_commons::registry::TOLERANCE_HIGH
    ); // (0.3 + 0.5) / 2
    assert_relative_eq!(
        p_mid[(1, 1)],
        0.6,
        epsilon = math_commons::registry::TOLERANCE_HIGH
    ); // (0.7 + 0.5) / 2
}

#[test]
#[verified_engine::verified]
fn test_shot_clock_urgency() {
    // Model basketball possession: as shot clock decreases, urgency increases
    let min_t = TimeIndex::new(0.0).unwrap();
    let max_t = TimeIndex::new(24.0).unwrap();
    let mut tensor = TransitionTensor::new(3, min_t, max_t);

    // States: 0=offense, 1=shot attempt, 2=turnover (absorbing)

    // At t=24 (full clock): patient, low shot rate
    let p_24 = DMatrix::from_row_slice(
        3,
        3,
        &[
            0.85, 0.10, 0.05, // Offense: mostly stay, few shots, few turnovers
            0.0, 1.0, 0.0, // Shot (absorbing)
            0.0, 0.0, 1.0, // Turnover (absorbing)
        ],
    );
    tensor
        .add_time_slice(TimeIndex::new(24.0).unwrap(), p_24)
        .unwrap();

    // At t=5 (expiring): urgent, high shot rate
    let p_5 = DMatrix::from_row_slice(
        3,
        3,
        &[
            0.40, 0.50, 0.10, // Offense: fewer transitions, many shots, more turnovers
            0.0, 1.0, 0.0, // Shot (absorbing)
            0.0, 0.0, 1.0, // Turnover (absorbing)
        ],
    );
    tensor
        .add_time_slice(TimeIndex::new(5.0).unwrap(), p_5)
        .unwrap();

    // Check interpolation at t=15
    let p_15 = tensor
        .transition_matrix_at(TimeIndex::new(15.0).unwrap())
        .unwrap();

    // Shot rate should be between 0.10 and 0.50
    let shot_rate_15 = p_15[(0, 1)];
    assert!(shot_rate_15 > 0.10);
    assert!(shot_rate_15 < 0.50);

    // At t=20 (closer to full clock), should be closer to patient behavior
    let p_20 = tensor
        .transition_matrix_at(TimeIndex::new(20.0).unwrap())
        .unwrap();
    let shot_rate_20 = p_20[(0, 1)];
    assert!(shot_rate_20 < shot_rate_15); // Less urgent than at t=15
}

#[test]
#[verified_engine::verified]
fn test_average_transition() {
    let min_t = TimeIndex::new(0.0).unwrap();
    let max_t = TimeIndex::new(10.0).unwrap();
    let mut tensor = TransitionTensor::new(2, min_t, max_t);

    let p1 = DMatrix::from_row_slice(2, 2, &[0.8, 0.2, 0.3, 0.7]);
    tensor
        .add_time_slice(TimeIndex::new(0.0).unwrap(), p1)
        .unwrap();

    let p2 = DMatrix::from_row_slice(2, 2, &[0.6, 0.4, 0.5, 0.5]);
    tensor
        .add_time_slice(TimeIndex::new(10.0).unwrap(), p2)
        .unwrap();

    let avg = tensor
        .average_transition(
            TimeIndex::new(0.0).unwrap(),
            TimeIndex::new(10.0).unwrap(),
            100,
        )
        .unwrap();

    // Average should be close to midpoint values
    assert_relative_eq!(avg[(0, 0)], 0.7, epsilon = 0.01);
    assert_relative_eq!(avg[(0, 1)], 0.3, epsilon = 0.01);
}

#[test]
#[verified_engine::verified]
fn test_average_transition_single_and_zero_samples() {
    let min_t = TimeIndex::new(0.0).unwrap();
    let max_t = TimeIndex::new(10.0).unwrap();
    let mut tensor = TransitionTensor::new(2, min_t, max_t);

    let p1 = DMatrix::from_row_slice(2, 2, &[0.8, 0.2, 0.3, 0.7]);
    tensor
        .add_time_slice(TimeIndex::new(0.0).unwrap(), p1)
        .unwrap();

    let p2 = DMatrix::from_row_slice(2, 2, &[0.6, 0.4, 0.5, 0.5]);
    tensor
        .add_time_slice(TimeIndex::new(10.0).unwrap(), p2)
        .unwrap();

    // num_samples == 0 returns InvalidState
    let zero_err = tensor
        .average_transition(
            TimeIndex::new(0.0).unwrap(),
            TimeIndex::new(10.0).unwrap(),
            0,
        )
        .unwrap_err();
    assert!(matches!(zero_err, MarkovError::InvalidState { .. }));

    // num_samples == 1 evaluates midpoint (t = 5.0) cleanly without NaN
    let single = tensor
        .average_transition(
            TimeIndex::new(0.0).unwrap(),
            TimeIndex::new(10.0).unwrap(),
            1,
        )
        .unwrap();
    assert_relative_eq!(single[(0, 0)], 0.7, epsilon = 1e-12);
    assert_relative_eq!(single[(0, 1)], 0.3, epsilon = 1e-12);
    assert_relative_eq!(single[(1, 0)], 0.4, epsilon = 1e-12);
    assert_relative_eq!(single[(1, 1)], 0.6, epsilon = 1e-12);

    // Out-of-bounds midpoint is still validated by transition_matrix_at
    let oob_err = tensor
        .average_transition(
            TimeIndex::new(20.0).unwrap(),
            TimeIndex::new(30.0).unwrap(),
            1,
        )
        .unwrap_err();
    assert!(matches!(oob_err, MarkovError::TimeIndexOutOfBounds { .. }));
}

#[test]
#[verified_engine::verified]
fn test_out_of_bounds_time() {
    let min_t = TimeIndex::new(0.0).unwrap();
    let max_t = TimeIndex::new(24.0).unwrap();
    let mut tensor = TransitionTensor::new(2, min_t, max_t);

    let p = DMatrix::from_row_slice(2, 2, &[0.7, 0.3, 0.4, 0.6]);

    // Try to add slice outside bounds
    let result = tensor.add_time_slice(TimeIndex::new(30.0).unwrap(), p);
    assert!(result.is_err());
}

#[test]
#[verified_engine::verified]
fn test_invalid_matrix() {
    let min_t = TimeIndex::new(0.0).unwrap();
    let max_t = TimeIndex::new(24.0).unwrap();
    let mut tensor = TransitionTensor::new(2, min_t, max_t);

    // Non-stochastic matrix (row doesn't sum to 1)
    let p = DMatrix::from_row_slice(2, 2, &[0.7, 0.2, 0.4, 0.6]);
    let result = tensor.add_time_slice(TimeIndex::new(12.0).unwrap(), p);
    assert!(result.is_err());
}
