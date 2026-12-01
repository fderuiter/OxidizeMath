// [cite:pure_combinatorics]
//! Unit tests for CSR metrics, combinatorial/normalized Laplacians, closed-form spectra, and Cheeger bounds.

use crate::{
    JacobiConfig, average_clustering_csr, build_complete_graph, build_cycle_graph,
    build_path_graph, build_petersen_graph, closeness_centrality_into, combinatorial_laplacian_csr,
    combinatorial_laplacian_dense, degree_centrality_into, diameter_csr,
    fiedler_algebraic_connectivity, solve_symmetric_jacobi, verify_cheeger_bounds,
};
use core::f64::consts::PI;
use verified_engine::engine::VerifiedEngine;

#[test]
fn path_and_cycle_closed_form_laplacian_spectra() {
    let mut rp = [0usize; 7];
    let mut ci = [0usize; 12];
    let mut cur = [0usize; 6];
    let p5 = build_path_graph(5, &mut rp, &mut ci, &mut cur).unwrap();

    let mut lap = [0.0f64; 36];
    let mut evals = [0.0f64; 6];
    let mut evecs = [0.0f64; 36];
    let mut fiedler = [0.0f64; 6];
    combinatorial_laplacian_dense(&p5, &mut lap).unwrap();
    solve_symmetric_jacobi(5, &mut lap, &mut evals, &mut evecs, JacobiConfig::default()).unwrap();
    for (k, &got) in evals.iter().enumerate().take(5) {
        let expected = 2.0 - 2.0 * (PI * (k as f64) / 5.0).cos();
        assert!((got - expected).abs() < 1e-9);
    }

    let c6 = build_cycle_graph(6, &mut rp, &mut ci, &mut cur).unwrap();
    let f_res = fiedler_algebraic_connectivity(
        &c6,
        &mut fiedler,
        &mut lap,
        &mut evals,
        &mut evecs,
        JacobiConfig::default(),
    )
    .unwrap();
    let expected_c6 = [0.0, 1.0, 1.0, 3.0, 3.0, 4.0];
    for (got, exp) in evals.iter().zip(expected_c6.iter()) {
        assert!((got - exp).abs() < 1e-9);
    }
    assert!((f_res.algebraic_connectivity - 1.0).abs() < 1e-9);
}

#[test]
fn complete_graph_and_petersen_closed_form_spectra_and_metrics() {
    let mut rp = [0usize; 11];
    let mut ci = [0usize; 30];
    let mut cur = [0usize; 10];
    let k5 = build_complete_graph(5, &mut rp, &mut ci, &mut cur).unwrap();
    let mut lap = [0.0f64; 100];
    let mut evals = [0.0f64; 10];
    let mut evecs = [0.0f64; 100];
    combinatorial_laplacian_dense(&k5, &mut lap).unwrap();
    solve_symmetric_jacobi(5, &mut lap, &mut evals, &mut evecs, JacobiConfig::default()).unwrap();
    assert!(evals[0].abs() < 1e-10);
    for &ev in &evals[1..5] {
        assert!((ev - 5.0).abs() < 1e-9);
    }

    let petersen = build_petersen_graph(&mut rp, &mut ci, &mut cur).unwrap();
    combinatorial_laplacian_dense(&petersen, &mut lap).unwrap();
    solve_symmetric_jacobi(
        10,
        &mut lap,
        &mut evals,
        &mut evecs,
        JacobiConfig::default(),
    )
    .unwrap();
    let expected = [0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 5.0, 5.0, 5.0, 5.0];
    for (got, exp) in evals.iter().zip(expected.iter()) {
        assert!((got - exp).abs() < 1e-9);
    }

    let mut dist = [0usize; 10];
    let mut queue = [0usize; 10];
    assert_eq!(
        diameter_csr(&petersen, &mut dist, &mut queue).unwrap(),
        Some(2)
    );
    assert!(average_clustering_csr(&petersen, &mut evals).unwrap().abs() < 1e-12);
    degree_centrality_into(&petersen, &mut evals).unwrap();
    assert!((evals[0] - (3.0 / 9.0)).abs() < 1e-12);
    closeness_centrality_into(&petersen, &mut evals, &mut dist, &mut queue).unwrap();
    assert!((evals[0] - 0.6).abs() < 1e-12);
}

#[test]
fn cheeger_inequality_holds_across_graph_families() {
    let mut rp = [0usize; 11];
    let mut ci = [0usize; 30];
    let mut cur = [0usize; 10];
    let mut lap = [0.0f64; 100];
    let mut evals = [0.0f64; 10];
    let mut evecs = [0.0f64; 100];
    let mut inv_deg = [0.0f64; 10];

    let p6 = build_path_graph(6, &mut rp, &mut ci, &mut cur).unwrap();
    assert!(
        verify_cheeger_bounds(
            &p6,
            &mut lap,
            &mut evals,
            &mut evecs,
            &mut inv_deg,
            JacobiConfig::default()
        )
        .unwrap()
        .satisfied
    );

    let c6 = build_cycle_graph(6, &mut rp, &mut ci, &mut cur).unwrap();
    assert!(
        verify_cheeger_bounds(
            &c6,
            &mut lap,
            &mut evals,
            &mut evecs,
            &mut inv_deg,
            JacobiConfig::default()
        )
        .unwrap()
        .satisfied
    );

    let k5 = build_complete_graph(5, &mut rp, &mut ci, &mut cur).unwrap();
    assert!(
        verify_cheeger_bounds(
            &k5,
            &mut lap,
            &mut evals,
            &mut evecs,
            &mut inv_deg,
            JacobiConfig::default()
        )
        .unwrap()
        .satisfied
    );
}

#[test]
fn csr_laplacian_and_verified_zero_alloc_petersen_spectral() {
    let mut rp = [0usize; 11];
    let mut ci = [0usize; 30];
    let mut cur = [0usize; 10];
    let mut lap = [0.0f64; 100];
    let mut evals = [0.0f64; 10];
    let mut evecs = [0.0f64; 100];
    let mut inv_deg = [0.0f64; 10];

    let petersen = build_petersen_graph(&mut rp, &mut ci, &mut cur).unwrap();
    let rep_pet = verify_cheeger_bounds(
        &petersen,
        &mut lap,
        &mut evals,
        &mut evecs,
        &mut inv_deg,
        JacobiConfig::default(),
    )
    .unwrap();
    assert!(rep_pet.satisfied);
    let mut l_rp = [0usize; 11];
    let mut l_ci = [0usize; 40];
    let mut l_val = [0.0f64; 40];
    let (n, nnz) =
        combinatorial_laplacian_csr(&petersen, &mut l_rp, &mut l_ci, &mut l_val).unwrap();
    assert_eq!((n, nnz), (10, 40));

    let ((lam2, ok), _) = VerifiedEngine::run_verified(|| {
        let mut fvec = [0.0f64; 10];
        let fr = fiedler_algebraic_connectivity(
            &petersen,
            &mut fvec,
            &mut lap,
            &mut evals,
            &mut evecs,
            JacobiConfig::default(),
        )
        .unwrap();
        let ch = verify_cheeger_bounds(
            &petersen,
            &mut lap,
            &mut evals,
            &mut evecs,
            &mut inv_deg,
            JacobiConfig::default(),
        )
        .unwrap();
        (fr.algebraic_connectivity, ch.satisfied)
    });
    assert!((lam2 - 2.0).abs() < 1e-9);
    assert!(ok);
}
