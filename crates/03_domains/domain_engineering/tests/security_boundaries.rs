//! Tier 5 numerical security suite for `domain_engineering`: `checked_mul` overflow, zero/unit
//! dimensions, `NaN`/`±Inf` rejection, and IEEE-754 subnormal stability under `VerifiedEngine::run_verified`.

use domain_engineering::engineering::radar::surface::{
    BiQuadraticSurface, radar_surface_workspace_bytes,
};
use domain_engineering::engineering::radar::tracking::{ConstantVelocityModel, TrackingFilter};
use engine_linalg::Point3;
use math_memory::OwnedByteArena;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

fn sample_points(z_scale: f64) -> [Point3<f64>; 9] {
    let mut pts = [Point3::origin(); 9];
    let coords = [-1.0, 0.0, 1.0];
    let mut idx = 0;
    for &x in &coords {
        for &y in &coords {
            let z = z_scale * (1.0 + 0.5 * x - 0.25 * y + 0.1 * x * x + 0.2 * y * y);
            pts[idx] = Point3::new(x, y, z);
            idx += 1;
        }
    }
    pts
}

#[test]
#[verified_engine::verified]
fn security_checked_mul_overflow_rejected() {
    let pts = sample_points(1.0);
    let surface = BiQuadraticSurface::fit(&pts).expect("fit quadratic surface");
    assert!(
        surface
            .try_generate_mesh((-1.0, 1.0), (-1.0, 1.0), usize::MAX)
            .is_err()
    );
    assert_eq!(radar_surface_workspace_bytes(usize::MAX), usize::MAX);
}

#[test]
#[verified_engine::verified]
fn security_zero_and_unit_resolution_guards_prevent_nan_division() {
    let pts = sample_points(1.0);
    let surface = BiQuadraticSurface::fit(&pts).expect("fit quadratic surface");

    let empty = surface
        .try_generate_mesh((-1.0, 1.0), (-1.0, 1.0), 0)
        .expect("resolution 0");
    assert!(empty.is_empty());

    let single = surface
        .try_generate_mesh((-2.0, 2.0), (-3.0, 3.0), 1)
        .expect("resolution 1");
    assert_eq!(single.len(), 1);
    assert!(single[0].coords.as_slice().iter().all(|v| v.is_finite()));
    assert!((single[0].x - (-2.0)).abs() < 1e-12);
    assert!((single[0].y - (-3.0)).abs() < 1e-12);

    assert!(BiQuadraticSurface::fit(&pts[..5]).is_none());
}

#[test]
#[verified_engine::verified]
fn security_nan_and_infinity_rejected() {
    let mut bad_pts = sample_points(1.0);
    bad_pts[3].z = f64::NAN;
    assert!(BiQuadraticSurface::fit(&bad_pts).is_none());
    bad_pts[3].z = f64::INFINITY;
    assert!(BiQuadraticSurface::fit(&bad_pts).is_none());

    let surface = BiQuadraticSurface::fit(&sample_points(1.0)).expect("fit valid surface");
    assert!(
        surface
            .try_generate_mesh((f64::NAN, 1.0), (-1.0, 1.0), 4)
            .is_err()
    );
    assert!(
        surface
            .try_generate_mesh((-1.0, 1.0), (0.0, f64::NEG_INFINITY), 4)
            .is_err()
    );
    assert!(surface.evaluate(f64::NAN, 0.0).is_nan());

    let model = ConstantVelocityModel::new(0.1, 0.05);
    assert!(TrackingFilter::try_new(f64::NAN, 0.1, model.clone()).is_err());
    assert!(TrackingFilter::try_new(0.0, f64::INFINITY, model).is_err());
}

#[test]
#[verified_engine::verified]
fn security_subnormal_stability_and_zero_heap_allocations() {
    let sub = f64::MIN_POSITIVE * 0.5;
    assert!(sub > 0.0 && !sub.is_normal());

    let sub_pts = sample_points(sub);
    let mut surface = BiQuadraticSurface::fit(&sample_points(1.0)).expect("initial surface");
    let mut arena = OwnedByteArena::with_capacity(radar_surface_workspace_bytes(sub_pts.len()));

    let ((fitted, z_eval), metrics) = VerifiedEngine::run_verified(|| {
        let ok = surface.fit_into_with_workspace(&sub_pts, &mut arena);
        let z = surface.evaluate(sub, -sub);
        (ok, z)
    });

    assert!(fitted);
    assert!(z_eval.is_finite());
    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(metrics.allocated_bytes, 0);
}
