pub fn assert_core_discrete_math_and_graph_bridge() {
    use oxidizemath::engine_linalg::{
        LinalgWorkspace, csr_graph_as_matrix_view, csr_laplacian_into_view,
        solve_laplacian_eigen_jacobi,
    };
    use oxidizemath::pure_coding::{Gf16, Rs1511Gf16};
    use oxidizemath::pure_combinatorics::csr::build_cycle_graph;
    use oxidizemath::pure_logic_order::{PowersetLattice, solve_tarski_lfp};

    let lat = PowersetLattice::new(3).unwrap();
    assert_eq!(solve_tarski_lfp(&lat, |&s| s | 0b101, 8).unwrap(), 0b101);

    let mut rp = [0usize; 5];
    let mut ci = [0usize; 8];
    let mut cur = [0usize; 4];
    let g = build_cycle_graph(4, &mut rp, &mut ci, &mut cur).unwrap();
    let ones = [1.0f64; 8];
    let adj = csr_graph_as_matrix_view(g, &ones).unwrap();
    assert_eq!(adj.nnz(), 8);

    let mut l_rp = [0usize; 5];
    let mut l_ci = [0usize; 12];
    let mut l_val = [0.0f64; 12];
    let lap = csr_laplacian_into_view(&g, &mut l_rp, &mut l_ci, &mut l_val).unwrap();
    assert_eq!(lap.nnz(), 12);

    let mut dense = [0.0f64; 16];
    let mut vals = [0.0f64; 4];
    let mut vecs = [0.0f64; 16];
    let mut ws_buf = [0.0f64; 32];
    let mut ws = LinalgWorkspace::new(&mut ws_buf);
    solve_laplacian_eigen_jacobi(&g, &mut dense, &mut vals, &mut vecs, 32, &mut ws).unwrap();
    assert!((vals[1] - 2.0).abs() < 1e-10);

    let rs = Rs1511Gf16::new();
    let msg = [Gf16::new(1); 11];
    let mut cw = rs.encode(&msg).unwrap();
    cw[1] = cw[1] + Gf16::new(7);
    let (decoded, count) = rs.decode(&cw).unwrap();
    assert_eq!((decoded, count), (msg, 1));
}

#[cfg(feature = "pure_math")]
#[test]
fn pure_math_facade_reexports_tier1_discrete_crates_and_graph_bridge() {
    use oxidizemath::pure_math::{coding, combinatorics, csr_laplacian_into_view, logic};

    assert_eq!(combinatorics::catalan(4).unwrap(), 14);
    assert!(logic::verify_induction(10, |n| n >= 1));
    let cw = coding::Hamming74Code::encode_bits([1, 1, 0, 1]).unwrap();
    assert_eq!(cw.len(), 7);

    let mut rp = [0usize; 4];
    let mut ci = [0usize; 6];
    let mut cur = [0usize; 3];
    let g = combinatorics::csr::build_cycle_graph(3, &mut rp, &mut ci, &mut cur).unwrap();
    let mut l_rp = [0usize; 4];
    let mut l_ci = [0usize; 9];
    let mut l_val = [0.0f64; 9];
    let view = csr_laplacian_into_view(&g, &mut l_rp, &mut l_ci, &mut l_val).unwrap();
    assert_eq!(view.nrows(), 3);
}
