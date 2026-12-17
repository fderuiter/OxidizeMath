//! Integration tests for test game theory.
use domain_economics::economics::game_theory::equilibrium::{
    BestResponseCorrespondence, BoxSet, ConvexSet, is_fixed_point,
};
use domain_economics::economics::game_theory::evolutionary::ReplicatorDynamics;
use domain_economics::economics::game_theory::mean_field::{
    Density, FixedPointSolver, MFGConfigBuilder, MFGSolver, Position,
};
use domain_economics::economics::game_theory::mechanism_design::distribution::Uniform;
use domain_economics::economics::game_theory::mechanism_design::optimal_reserve_price;
use engine_linalg::DenseVector as DVector;
use engine_linalg::{DenseMatrix, DenseVector};
use std::num::NonZeroUsize;

#[test]
#[verified_engine::verified]
fn test_equilibrium_integration() {
    let box_set = BoxSet::new(vec![0.0], vec![1.0]);
    assert!(box_set.contains(&DVector::from_vec(vec![0.5])));

    // Check trivial fixed point
    let correspondence = BestResponseCorrespondence {
        mapping: Box::new(|x| x.clone()),
        tolerance: math_commons::registry::TOLERANCE_FAST,
    };
    assert!(is_fixed_point(
        &correspondence,
        &DVector::from_vec(vec![0.5])
    ));
}

#[test]
#[verified_engine::verified]
fn test_mean_field_integration() {
    let config = MFGConfigBuilder::new()
        .viscosity(0.1)
        .time_horizon(1.0)
        .grid_points(NonZeroUsize::new(10).unwrap())
        .time_steps(NonZeroUsize::new(10).unwrap())
        .space_bounds(-1.0, 1.0)
        .expect("Space bounds must be valid")
        .build()
        .expect("Config should build");

    let solver = FixedPointSolver::new(2);
    let _res = solver.solve(
        &config,
        &|_p: Position, d: Density| d.0 * d.0,
        &|_p: Position, _d: Density| 0.0,
        &|_p: Position| 1.0,
    );
}

#[test]
#[verified_engine::verified]
fn test_evolutionary_integration() {
    let payoff = DenseMatrix::from_row_slice(2, 2, &[3.0, 0.0, 5.0, 1.0]); // Prisoner's Dilemma-ish
    let system = ReplicatorDynamics::new(payoff).unwrap();
    let traj = system.simulate(DenseVector::from_vec(vec![0.5, 0.5]), 1.0, 0.1);
    assert!(!traj.is_empty());
}

#[test]
#[verified_engine::verified]
fn test_mechanism_integration() {
    let dist = Uniform::new(0.0, 1.0).unwrap();
    let r = optimal_reserve_price(&dist, 0.0, 1.0);
    assert!((r - 0.5).abs() < 1e-2);
}

#[test]
#[verified_engine::verified]
fn test_bimatrix_best_response_asymmetric_2x4_row_major_indexing() {
    use domain_economics::economics::game_theory::equilibrium::BimatrixBestResponse;

    // 2x4 game with unique payoffs per cell so any transposition panics or yields wrong utilities.
    // Row 0: [1, 2, 9, 3], Row 1: [4, 5, 6, 7]
    let payoff_a = [1.0, 2.0, 9.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    // Row 0: [2, 1, 8, 4], Row 1: [3, 9, 1, 2]
    let payoff_b = [2.0, 1.0, 8.0, 4.0, 3.0, 9.0, 1.0, 2.0];
    let br = BimatrixBestResponse {
        payoff_a: &payoff_a,
        payoff_b: &payoff_b,
        rows: 2,
        cols: 4,
        tolerance: 1.0e-12,
    };

    // Pure Nash equilibrium at (row 0, col 2): A gets 9 vs 6; B gets 8 vs max(2,1,8,4)=8.
    let eq_a = [1.0, 0.0];
    let eq_b = [0.0, 0.0, 1.0, 0.0];
    assert!(br.unilateral_regret(&eq_a, &eq_b) < 1.0e-12);
    let joint_eq = DVector::from_vec(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    assert!(is_fixed_point(&br, &joint_eq));

    // At (row 1, col 3): A gets 7 vs 3 (regret 0), B gets 2 vs 9 (regret 7).
    let off_a = [0.0, 1.0];
    let off_b = [0.0, 0.0, 0.0, 1.0];
    assert!((br.unilateral_regret(&off_a, &off_b) - 7.0).abs() < 1.0e-12);
    let joint_off = DVector::from_vec(vec![0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
    assert!(!is_fixed_point(&br, &joint_off));
}
