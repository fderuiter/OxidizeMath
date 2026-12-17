//! Tier 5 numerical security suite for `domain_ai`: `checked_mul` overflow, zero/unit dimensions,
//! `NaN`/`±Inf` rejection, and IEEE-754 subnormal stability under `VerifiedEngine::run_verified`.

use domain_ai::ai::optimization::cross_entropy_softmax_prime_into;
use domain_ai::ai::sds::rendering::{
    RenderContext, positional_encoding, stratified_sampling_with_rng, try_generate_ray_bundle,
};
use engine_linalg::{DenseVector as DVector, Mat4 as Matrix4};
use oxidize_core::rng::OxidizeRng;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_checked_mul_overflow_rejected() {
    let mut ctx = RenderContext::new();
    assert!(ctx.try_resize(usize::MAX, 2, 8).is_err());

    let pose = Matrix4::<f64>::identity();
    assert!(try_generate_ray_bundle(&pose, usize::MAX, 2, 0.8).is_err());
    assert!(positional_encoding(0.5, usize::MAX).is_empty());
}

#[test]
#[verified_engine::verified]
fn security_zero_and_unit_dimensions_produce_no_nans() {
    let pose = Matrix4::<f64>::identity();
    let empty_w = try_generate_ray_bundle(&pose, 0, 16, 0.8).expect("0x16 bundle");
    assert!(empty_w.rays.is_empty());
    let empty_h = try_generate_ray_bundle(&pose, 16, 0, 0.8).expect("16x0 bundle");
    assert!(empty_h.rays.is_empty());

    let unit = try_generate_ray_bundle(&pose, 1, 1, 0.8).expect("1x1 bundle");
    assert_eq!(unit.rays.len(), 1);
    assert!(unit.rays[0].origin.iter().all(|v| v.is_finite()));
    assert!(unit.rays[0].direction.iter().all(|v| v.is_finite()));
    assert!((unit.rays[0].direction.norm() - 1.0).abs() < 1e-12);

    let mut rng = OxidizeRng::new(42);
    let mut samples = [1.0_f64; 4];
    stratified_sampling_with_rng(0.5, 2.5, 0, &mut rng, &mut samples);
    assert!(samples.iter().all(|v| v.is_finite()));
}

#[test]
#[verified_engine::verified]
fn security_nan_and_infinity_rejected_or_sanitized() {
    let pose = Matrix4::<f64>::identity();
    assert!(try_generate_ray_bundle(&pose, 4, 4, f64::NAN).is_err());
    assert!(try_generate_ray_bundle(&pose, 4, 4, f64::INFINITY).is_err());
    assert!(try_generate_ray_bundle(&pose, 4, 4, 0.0).is_err());
    assert!(try_generate_ray_bundle(&pose, 4, 4, std::f64::consts::PI).is_err());

    let mut bad_pose = pose;
    bad_pose[(0, 3)] = f64::NAN;
    assert!(try_generate_ray_bundle(&bad_pose, 4, 4, 0.8).is_err());
    bad_pose[(0, 3)] = f64::NEG_INFINITY;
    assert!(try_generate_ray_bundle(&bad_pose, 4, 4, 0.8).is_err());

    let mut rng = OxidizeRng::new(7);
    let mut out = [9.0_f64; 4];
    stratified_sampling_with_rng(f64::NAN, 1.0, 4, &mut rng, &mut out);
    assert_eq!(out, [0.0; 4]);
    let enc = positional_encoding(f64::INFINITY, 3);
    assert_eq!(enc, vec![0.0; 6]);
}

#[test]
#[verified_engine::verified]
fn security_subnormal_stability_and_zero_heap_allocations() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let logits = DVector::from_vec(vec![sub, -sub, 0.0, sub * 2.0]);
    let target = DVector::from_vec(vec![0.0, 1.0, 0.0, 0.0]);
    let mut grad = DVector::zeros(4);
    let mut rng = OxidizeRng::new(123);
    let mut ray_t = [0.0_f64; 8];

    let (_, metrics) = VerifiedEngine::run_verified(|| {
        cross_entropy_softmax_prime_into(&logits, &target, &mut grad);
        stratified_sampling_with_rng(sub, sub * 16.0, 8, &mut rng, &mut ray_t);
    });

    assert!(grad.iter().all(|v| v.is_finite()));
    assert!(grad.sum().abs() < 1e-12);
    assert!(ray_t.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(metrics.allocated_bytes, 0);
}
