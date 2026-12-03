//! Tier 5 numerical security suite for `domain_biology`: `checked_mul` overflow, zero/unit dimensions,
//! `NaN`/`±Inf` rejection, and IEEE-754 subnormal stability under `VerifiedEngine::run_verified`.

use domain_biology::biology::diffusion::fd2d::CellMask2D;
use domain_biology::biology::neuroscience::{HodgkinHuxleyNeuron, KuramotoNetwork};
use domain_biology::biology::reaction_diffusion::ChemicalState;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_checked_mul_overflow_rejected() {
    assert!(KuramotoNetwork::try_new(usize::MAX, 1.0).is_err());
    assert!(ChemicalState::try_new(usize::MAX, 2).is_err());
    assert!(CellMask2D::try_new(usize::MAX, 2).is_err());
}

#[test]
#[verified_engine::verified]
fn security_zero_and_unit_dimension_guards() {
    assert!(KuramotoNetwork::try_new(0, 1.0).is_err());
    assert!(CellMask2D::try_new(0, 4).is_err());
    assert!(CellMask2D::try_new(4, 0).is_err());

    let mut unit_net = KuramotoNetwork::try_new(1, 1.5).expect("single-node Kuramoto");
    unit_net.step(0.01);
    let (r, psi) = unit_net.order_parameter();
    assert!((r - 1.0).abs() < 1e-12);
    assert!(psi.is_finite());

    let empty_chem = ChemicalState::try_new(0, 0).expect("0x0 chemical state");
    assert_eq!(empty_chem.num_species(), 0);
    assert_eq!(empty_chem.grid_size(), 0);
}

#[test]
#[verified_engine::verified]
fn security_nan_and_infinity_rejected() {
    assert!(KuramotoNetwork::try_new(4, f64::NAN).is_err());
    assert!(KuramotoNetwork::try_new(4, f64::INFINITY).is_err());
    assert!(KuramotoNetwork::try_new(4, f64::NEG_INFINITY).is_err());
    assert!(KuramotoNetwork::try_new(4, -0.5).is_err());

    let mut fallback = KuramotoNetwork::new(4, f64::NAN);
    fallback.step(0.01);
    let (r, psi) = fallback.order_parameter();
    assert!(r.is_finite() && psi.is_finite());
}

#[test]
#[verified_engine::verified]
fn security_subnormal_stability_and_zero_heap_allocations() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let mut net = KuramotoNetwork::try_new(8, sub).expect("subnormal coupling");
    let mut hh = HodgkinHuxleyNeuron::new(-65.0 + sub);

    let ((r, psi, v_mem), metrics) = VerifiedEngine::run_verified(|| {
        for _ in 0..8 {
            net.step(sub);
            hh.update(sub, sub);
        }
        let (r, psi) = net.order_parameter();
        (r, psi, hh.v())
    });

    assert!(r.is_finite() && (0.0..=1.0 + 1e-12).contains(&r));
    assert!(psi.is_finite());
    assert!(v_mem.is_finite());
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(metrics.allocated_bytes, 0);
}
