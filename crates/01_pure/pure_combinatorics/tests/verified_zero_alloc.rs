//! Zero-allocation steady-state verification tests for `pure_combinatorics`.
// [cite:pure_combinatorics]

use pure_combinatorics::{
    GraphicMatroid, JacobiConfig, build_petersen_graph, catalan, diameter_csr, fano_plane_bibd,
    fiedler_algebraic_connectivity, ogf_inv, solve_matroid_intersection,
};
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn verified_zero_alloc_spectral_matroid_and_designs() {
    let mut rp = [0usize; 11];
    let mut ci = [0usize; 30];
    let mut cur = [0usize; 10];
    let mut lap = [0.0f64; 100];
    let mut evals = [0.0f64; 10];
    let mut evecs = [0.0f64; 100];
    let mut fvec = [0.0f64; 10];
    let mut dist = [0usize; 10];
    let mut queue = [0usize; 10];
    let mut fib = [0.0f64; 6];
    let edges1 = [(0, 1), (1, 2), (0, 2), (2, 3)];
    let edges2 = [(0, 1), (0, 2), (1, 2), (1, 3)];

    let ((lambda2, diam, common_sz, c6, fano_b, fib5), _) = VerifiedEngine::run_verified(|| {
        let g = build_petersen_graph(&mut rp, &mut ci, &mut cur).unwrap();
        let f_res = fiedler_algebraic_connectivity(
            &g,
            &mut fvec,
            &mut lap,
            &mut evals,
            &mut evecs,
            JacobiConfig::default(),
        )
        .unwrap();
        let d = diameter_csr(&g, &mut dist, &mut queue).unwrap();
        let m1 = GraphicMatroid::new(4, &edges1).unwrap();
        let m2 = GraphicMatroid::new(4, &edges2).unwrap();
        let inter = solve_matroid_intersection(&m1, &m2).unwrap();
        ogf_inv(&[1.0, -1.0, -1.0, 0.0, 0.0, 0.0], &mut fib).unwrap();
        (
            f_res.algebraic_connectivity,
            d,
            inter.count_ones(),
            catalan(6).unwrap(),
            fano_plane_bibd().unwrap().params().b,
            fib[5],
        )
    });
    assert!((lambda2 - 2.0).abs() < 1e-9);
    assert_eq!((diam, common_sz, c6, fano_b), (Some(2), 3, 132, 7));
    assert!((fib5 - 8.0).abs() < 1e-12);
}
