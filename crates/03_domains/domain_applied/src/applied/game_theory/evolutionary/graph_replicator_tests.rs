use super::*;

#[test]
#[verified_engine::verified]
fn test_try_step_and_try_evolve_reject_invalid_dt_and_excessive_steps() {
    let payoff = DMatrix::from_row_slice(2, 2, &[3.0, 0.0, 4.0, 1.0]);
    let edges = vec![(0, 1, 1.0), (1, 2, 1.0)];
    let mut sys =
        GraphReplicatorSystem::from_population_mean(3, &payoff, &edges, &[0.5, 0.5]).unwrap();

    assert!(matches!(
        sys.try_step(0.0),
        Err(GameTheoryError::InvalidParameter { ref name, .. }) if name == "dt"
    ));
    assert!(matches!(
        sys.try_step(-0.1),
        Err(GameTheoryError::InvalidParameter { ref name, .. }) if name == "dt"
    ));
    assert!(matches!(
        sys.try_evolve(10, f64::NAN),
        Err(GameTheoryError::InvalidParameter { ref name, .. }) if name == "dt"
    ));
    assert!(matches!(
        sys.try_evolve(MAX_GRAPH_REPLICATOR_STEPS + 1, 0.05),
        Err(GameTheoryError::InvalidParameter { ref name, .. }) if name == "steps"
    ));
    assert!(sys.try_evolve(8, 0.05).is_ok());
}

// [cite:graph_parameters_rust]
