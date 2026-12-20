//! Integration tests verifying zero-allocation hot paths for 3D TDA filtration and Z₂ homology.
#![cfg_attr(any(), verified(opt_out = "tests"))]

use pure_math::pure_math::statistics::tda::{
    PersistenceInterval, Point2D, Point3D, PointCloud, TdaFiltrationWorkspace, betti_numbers,
    farthest_point_landmarks_into, vietoris_rips_from_distances,
};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn test_tda_3d_filtration_and_landmarking_zero_allocation_hot_path() {
    let raw_points: Vec<Point3D> = (0..128)
        .map(|i| {
            let t = i as f64 * 0.12;
            Point3D::new(8.0 * t.cos(), 8.0 * t.sin(), (0.5 * t).sin() * 4.0)
        })
        .collect();
    let radii: [f64; 24] = std::array::from_fn(|i| i as f64 * 0.75);

    let mut min_dist_sq = vec![f64::INFINITY; raw_points.len()];
    let mut landmarks = vec![Point3D::new(0.0, 0.0, 0.0); 64];
    let mut workspace = TdaFiltrationWorkspace::with_capacity(64);
    let mut intervals: Vec<PersistenceInterval> = Vec::with_capacity(128);

    let ((b0, b1, interval_count), _metrics) = VerifiedEngine::run_verified(|| {
        let count =
            farthest_point_landmarks_into(&raw_points, 64, &mut min_dist_sq, &mut landmarks)
                .expect("landmark subsampling");
        workspace
            .load_points_3d(&landmarks[..count])
            .expect("load 3d distances");
        let step = workspace
            .evaluate_radius(count, 4.5)
            .expect("single radius evaluation");
        workspace
            .compute_persistence_into(count, &radii, &mut intervals)
            .expect("24-step persistence sweep");
        (step.beta0, step.beta1, intervals.len())
    });

    assert_eq!(b0, 1);
    assert!(b1 >= 1);
    assert!(interval_count >= 64);
}

#[test]
fn test_tda_n100_50_step_monotonic_backwards_and_unsorted_zero_alloc_parity() {
    let points: Vec<Point2D> = (0..100)
        .map(|i| {
            let ring_r = if i < 60 { 5.0 } else { 2.2 };
            let angle = (i as f64) * 2.0 * std::f64::consts::PI / 50.0;
            Point2D::new(ring_r * angle.cos(), ring_r * angle.sin())
        })
        .collect();
    let cloud = PointCloud::new(points.clone()).unwrap();
    let dist = cloud.distance_matrix();
    let radii: [f64; 50] = std::array::from_fn(|k| k as f64 * 0.14);
    let mut unsorted_radii = radii;
    unsorted_radii.reverse();

    let mut workspace = TdaFiltrationWorkspace::with_capacity(100);
    let mut sorted_intervals: Vec<PersistenceInterval> = Vec::with_capacity(256);
    let mut unsorted_intervals: Vec<PersistenceInterval> = Vec::with_capacity(256);
    let mut step_bettis = [(0_usize, 0_usize); 8];
    let probe_radii = [0.0, 0.6, 1.4, 2.5, 3.8, 1.4, 0.6, 4.5];

    let ((), _metrics) = VerifiedEngine::run_verified(|| {
        workspace
            .load_points_2d(&points)
            .expect("load 100 2D points without allocation");
        for &r in &radii {
            let _ = workspace.evaluate_radius(100, r).expect("monotonic step");
        }
        for (slot, &r) in step_bettis.iter_mut().zip(probe_radii.iter()) {
            let step = workspace
                .evaluate_radius(100, r)
                .expect("forward and backward radius evaluation");
            *slot = (step.beta0, step.beta1);
        }
        workspace
            .compute_persistence_into(100, &radii, &mut sorted_intervals)
            .expect("50-step sorted persistence");
        workspace
            .compute_persistence_into(100, &unsorted_radii, &mut unsorted_intervals)
            .expect("50-step unsorted persistence");
    });

    assert_eq!(sorted_intervals, unsorted_intervals);
    for (&actual, &r) in step_bettis.iter().zip(probe_radii.iter()) {
        let reference = vietoris_rips_from_distances(&dist, r).unwrap();
        assert_eq!(
            actual,
            betti_numbers(&reference).unwrap(),
            "mismatch at r={r}"
        );
    }
}

#[test]
fn test_tda_workspace_distance_and_triangle_reduction_with_oversized_stride() {
    // Capacity (16) exceeds active_n (5) so stride = 16 != active_n.
    let points = [
        Point2D::new(0.0, 0.0),
        Point2D::new(1.0, 0.0),
        Point2D::new(1.0, 1.2),
        Point2D::new(0.0, 1.2),
        Point2D::new(3.5, 0.4),
    ];
    let mut workspace = TdaFiltrationWorkspace::with_capacity(16);
    workspace.load_points_2d(&points).expect("load 2d points");

    for (i, pi) in points.iter().enumerate() {
        for (j, pj) in points.iter().enumerate() {
            let expected = (pi.x - pj.x).hypot(pi.y - pj.y);
            assert!(
                (workspace.distance(points.len(), i, j) - expected).abs() < 1e-12,
                "distance({i}, {j}) mismatch"
            );
        }
    }

    // At radius 1.25 the 4-cycle forms (beta1 = 1); at radius 1.65 diagonals close triangles (beta1 = 0).
    let loop_step = workspace
        .evaluate_radius(points.len(), 1.25)
        .expect("cycle radius");
    assert_eq!(loop_step.beta1, 1);

    let filled_step = workspace
        .evaluate_radius(points.len(), 1.65)
        .expect("filled radius");
    assert_eq!(filled_step.beta1, 0);
}

#[test]
fn test_tda_workspace_elder_rule_h1_pairing_zero_alloc() {
    let a = 0.70_f64;
    let b = (1.05_f64 * 1.05 - a * a).sqrt();
    let h = 1.075_f64;
    let dx = (1.25_f64 * 1.25 - h * h).sqrt();
    let w = 0.60 + dx;
    let center_x = a + 0.90 + w;
    let pts = [
        Point2D::new(a, 0.0),
        Point2D::new(0.0, b),
        Point2D::new(-a, 0.0),
        Point2D::new(0.0, -b),
        Point2D::new(center_x - w, 0.0),
        Point2D::new(center_x - 0.60, h),
        Point2D::new(center_x + 0.60, h),
        Point2D::new(center_x + w, 0.0),
        Point2D::new(center_x + 0.60, -h),
        Point2D::new(center_x - 0.60, -h),
    ];
    let radii: [f64; 51] = std::array::from_fn(|k| k as f64 * 0.05);
    let mut workspace = TdaFiltrationWorkspace::with_capacity(16);
    let mut intervals = Vec::with_capacity(64);

    let ((), _metrics) = VerifiedEngine::run_verified(|| {
        workspace.load_points_2d(&pts).expect("load bridged loops");
        workspace
            .compute_persistence_into(pts.len(), &radii, &mut intervals)
            .expect("zero-alloc Elder-Rule persistence");
    });

    let mut h1: Vec<PersistenceInterval> = intervals
        .into_iter()
        .filter(|iv| iv.dimension == 1)
        .collect();
    h1.sort_by(|x, y| x.birth.total_cmp(&y.birth));
    assert_eq!(h1.len(), 2);
    assert!((h1[0].birth - 1.05).abs() < 1e-12);
    assert!((h1[0].death - 1.40).abs() < 1e-12);
    assert!((h1[1].birth - 1.25).abs() < 1e-12);
    assert!((h1[1].death - 2.15).abs() < 1e-12);
}
