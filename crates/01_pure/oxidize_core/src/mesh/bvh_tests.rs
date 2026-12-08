use super::*;
use crate::mesh::Surface;

#[test]
fn test_flat_bvh_clustered_8001_vertices_logarithmic_and_zero_alloc() {
    let mut points = Vec::with_capacity(8001);
    for ix in 0..20 {
        for iy in 0..20 {
            for iz in 0..20 {
                points.push([ix as f64 * 0.01, iy as f64 * 0.01, iz as f64 * 0.01]);
            }
        }
    }
    points.push([1000.0, 0.0, 0.0]);
    let surface = Surface::from_vertices(points.clone());

    let mut bvh = FlatBvh::with_capacity(points.len());
    let query = [0.095, 0.095, 0.095];

    let ((dist, stats, nearest), _metrics) =
        verified_engine::engine::VerifiedEngine::run_verified(|| {
            assert!(bvh.build_in_place(&surface.vertices));
            let (d, s) = bvh.shortest_distance_with_stats(&query);
            let n = bvh.nearest_point(&query);
            (d, s, n)
        });

    let expected = points
        .iter()
        .map(|p| {
            ((p[0] - query[0]).powi(2) + (p[1] - query[1]).powi(2) + (p[2] - query[2]).powi(2))
                .sqrt()
        })
        .fold(f64::INFINITY, f64::min);
    assert!((dist - expected).abs() < 1e-12);
    assert!((nearest.unwrap().2 - expected).abs() < 1e-12);
    assert!(
        stats.points_tested < 100,
        "expected logarithmic point tests, got {}",
        stats.points_tested
    );
}

#[test]
fn test_flat_bvh_aabb_query_and_edge_cases() {
    let empty = FlatBvh::new();
    assert!(empty.is_empty());
    assert_eq!(empty.shortest_distance(&[0.0; 3]), f64::INFINITY);
    assert!(empty.nearest_point(&[0.0; 3]).is_none());

    let pts = [
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
        [10.0, 10.0, 10.0],
    ];
    let bvh = FlatBvh::from_points(&pts);
    assert!(bvh.shortest_distance(&[f64::NAN, 0.0, 0.0]).is_nan());
    let mut out = [0usize; 8];
    let count = bvh.query_aabb_into(&[-0.5, -0.5, -0.5], &[1.5, 1.5, 1.5], &mut out);
    assert_eq!(count, 2);
}
