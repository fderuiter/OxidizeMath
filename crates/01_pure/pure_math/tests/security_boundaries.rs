//! Tier 5 numerical security suite for `pure_math`: `checked_mul` overflow, zero/unit dimensions,
//! `NaN`/`±Inf` rejection, and IEEE-754 subnormal stability under `VerifiedEngine::run_verified`.

use math_scalars::DenseVector as DVector;
use pure_math::pure_math::algorithmic_information::fractran::{FractranError, FractranProgram};
use pure_math::pure_math::analysis::optimization::{Adam, Optimizer};
use pure_math::pure_math::graph_theory::max_flow_min_cut::{
    EdmondsKarpScratch, solve_max_flow_min_cut_in_place,
};
use pure_math::pure_math::statistics::tda::{
    Point2D, TdaFiltrationWorkspace, vietoris_rips_from_distances,
};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn security_checked_mul_and_capacity_overflow_rejected() {
    let mut flow_scratch = EdmondsKarpScratch::with_capacity(4, 4);
    let edges = [(0_usize, 1_usize, 1.0_f64)];
    assert!(flow_scratch.prepare(usize::MAX, &edges, true).is_err());

    assert!(matches!(
        FractranProgram::try_new(Vec::new()),
        Err(FractranError::EmptyProgram)
    ));
    assert!(matches!(
        FractranProgram::try_from_pairs(&[]),
        Err(FractranError::EmptyProgram)
    ));
    let valid_prog = FractranProgram::parse_fractions("3/2").expect("parse 3/2");
    assert!(matches!(
        valid_prog.compile_for_initial(0),
        Err(FractranError::InitialValueZero)
    ));
}

#[test]
#[verified_engine::verified]
fn security_zero_and_unit_dimension_guards() {
    let mut ws = TdaFiltrationWorkspace::with_capacity(4);
    let mut intervals = Vec::with_capacity(8);
    assert!(ws.evaluate_radius(0, 1.0).is_err());
    assert!(
        ws.compute_persistence_into(0, &[0.5], &mut intervals)
            .is_err()
    );

    let single = [Point2D::new(0.0, 0.0)];
    ws.load_points_2d(&single).expect("unit point cloud loads");
    let step = ws.evaluate_radius(1, 0.0).expect("unit filtration step");
    assert_eq!(step.beta0, 1);
    assert_eq!(step.beta1, 0);

    let vr_empty = vietoris_rips_from_distances(&[], 1.0);
    assert!(vr_empty.is_err());
}

#[test]
#[verified_engine::verified]
fn security_nan_and_infinity_rejected() {
    assert!(Adam::<f64, u32>::new(f64::NAN).is_err());
    assert!(Adam::<f64, u32>::new(f64::INFINITY).is_err());
    assert!(Adam::<f64, u32>::new(-0.01).is_err());

    let mut adam = Adam::<f64, u32>::new(0.01).expect("valid Adam");
    let mut param = DVector::from_vec(vec![1.0, 2.0]);
    let nan_grad = DVector::from_vec(vec![f64::NAN, 0.5]);
    let inf_grad = DVector::from_vec(vec![0.5, f64::NEG_INFINITY]);
    assert!(adam.update_vector(1, &mut param, &nan_grad).is_err());
    assert!(adam.update_vector(1, &mut param, &inf_grad).is_err());

    let mut ws = TdaFiltrationWorkspace::with_capacity(4);
    let pts = [Point2D::new(0.0, 0.0), Point2D::new(1.0, 0.0)];
    ws.load_points_2d(&pts).expect("valid 2-point cloud");
    assert!(ws.evaluate_radius(2, f64::NAN).is_err());
    assert!(ws.evaluate_radius(2, f64::INFINITY).is_err());
    assert!(ws.evaluate_radius(2, -1.0).is_err());
}

#[test]
#[verified_engine::verified]
fn security_subnormal_stability_and_zero_heap_allocations() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let mut adam = Adam::<f64, u32>::new(1e-3).expect("valid Adam");
    let mut param = DVector::from_vec(vec![sub, -sub, 1.0]);
    let grad = DVector::from_vec(vec![sub, sub, -sub]);
    let _ = adam.get_state(7, (3, 1));

    let edges = [(0_usize, 1_usize, sub), (1_usize, 2_usize, sub)];
    let mut flow_ws = EdmondsKarpScratch::with_capacity(3, 2);
    flow_ws.prepare(3, &edges, true).expect("subnormal edges");
    let mut flows = [0.0_f64; 2];
    let mut cut_mask = [false; 3];

    let ((adam_ok, flow_res), metrics) = VerifiedEngine::run_verified(|| {
        let a = adam.update_vector(7, &mut param, &grad);
        let f = solve_max_flow_min_cut_in_place(&mut flow_ws, 0, 2, &mut flows, &mut cut_mask);
        (a, f)
    });

    assert!(adam_ok.is_ok());
    assert!(param.iter().all(|v| v.is_finite()));
    let summary = flow_res.expect("subnormal max-flow succeeds");
    assert!(summary.max_flow.is_finite() && summary.max_flow >= 0.0);
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(metrics.allocated_bytes, 0);
}
