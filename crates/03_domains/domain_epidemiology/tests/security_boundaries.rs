//! Tier 5 numerical security suite for `domain_epidemiology`: `checked_mul` overflow, zero/unit
//! dimensions, `NaN`/`±Inf` rejection, and IEEE-754 subnormal stability under `VerifiedEngine::run_verified`.

use domain_epidemiology::epidemiology::matrix_dynamics::{
    calculate_r0_from_flat_matrices, calculate_r0_matrix,
};
use domain_epidemiology::epidemiology::networks::{NetworkEpidemicModel, NodeState};
use engine_linalg::DenseMatrix;
use oxidize_core::rng::OxidizeRng;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_checked_mul_overflow_and_shape_mismatch_rejected() {
    assert!(calculate_r0_from_flat_matrices(usize::MAX, &[1.0], &[1.0]).is_err());
    assert!(calculate_r0_from_flat_matrices(2, &[1.0, 0.0, 0.0], &[1.0; 4]).is_err());
}

#[test]
#[verified_engine::verified]
fn security_zero_and_unit_dimension_guards() {
    assert!(calculate_r0_from_flat_matrices(0, &[], &[]).is_err());
    let empty = DenseMatrix::<f64>::zeros(0, 0);
    assert!(calculate_r0_matrix(&empty, &empty).is_err());

    let r0_unit = calculate_r0_from_flat_matrices(1, &[0.6], &[0.2]).expect("1x1 R0");
    assert!((r0_unit - 3.0).abs() < 1e-12);

    assert!(
        NetworkEpidemicModel::builder()
            .num_nodes(0)
            .parameters(0.3, 0.1)
            .build()
            .is_err()
    );
}

#[test]
#[verified_engine::verified]
fn security_nan_and_infinity_rejected() {
    assert!(calculate_r0_from_flat_matrices(1, &[f64::NAN], &[0.5]).is_err());
    assert!(calculate_r0_from_flat_matrices(1, &[0.5], &[f64::INFINITY]).is_err());
    assert!(calculate_r0_from_flat_matrices(1, &[0.5], &[0.0]).is_err());

    assert!(
        NetworkEpidemicModel::builder()
            .num_nodes(2)
            .parameters(f64::NAN, 0.1)
            .states(vec![NodeState::Infected, NodeState::Susceptible])
            .positions(vec![[0.0, 0.0], [1.0, 0.0]])
            .adjacency(vec![vec![1], vec![0]])
            .build()
            .is_err()
    );
}

#[test]
#[verified_engine::verified]
fn security_subnormal_stability_and_zero_heap_allocations() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let r0_sub = calculate_r0_from_flat_matrices(1, &[sub], &[1.0]).expect("subnormal F matrix");
    assert!(r0_sub.is_finite() && r0_sub >= 0.0);

    let mut net = NetworkEpidemicModel::builder()
        .num_nodes(4)
        .parameters(sub, sub)
        .states(vec![
            NodeState::Infected,
            NodeState::Susceptible,
            NodeState::Susceptible,
            NodeState::Recovered,
        ])
        .positions(vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        .adjacency(vec![vec![1, 2], vec![0, 3], vec![0, 3], vec![1, 2]])
        .build()
        .expect("valid subnormal network epidemic model");
    let mut rng = OxidizeRng::new(17);

    let (active_nodes, metrics) = VerifiedEngine::run_verified(|| {
        for _ in 0..16 {
            net.step_with_rng(&mut rng);
        }
        net.states().len()
    });

    assert_eq!(active_nodes, 4);
    assert!(net.effective_r0().is_finite());
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(metrics.allocated_bytes, 0);
}
