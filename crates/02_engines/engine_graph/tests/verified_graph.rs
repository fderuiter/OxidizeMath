// [cite:engine_graph]
//! Comprehensive accuracy and `VerifiedAllocator` zero-heap-allocation verification tests for
//! all Tier 2 `engine_graph` solvers.

use engine_graph::*;
use math_memory::OwnedByteArena;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static TEST_ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

fn make_ring_64() -> CsrGraph<f64> {
    let mut edges = Vec::with_capacity(64);
    for i in 0..64 {
        edges.push((i, (i + 1) % 64));
    }
    build_unweighted_csr(64, &edges, true).unwrap()
}

fn make_complete_graph(n: usize) -> CsrGraph<f64> {
    let mut edges = Vec::new();
    for u in 0..n {
        for v in (u + 1)..n {
            edges.push((u, v));
        }
    }
    build_unweighted_csr(n, &edges, true).unwrap()
}

fn make_k33() -> CsrGraph<f64> {
    let mut edges = Vec::new();
    for u in 0..3 {
        for v in 3..6 {
            edges.push((u, v));
        }
    }
    build_unweighted_csr(6, &edges, true).unwrap()
}

fn make_petersen() -> CsrGraph<f64> {
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 0),
        (0, 5),
        (1, 6),
        (2, 7),
        (3, 8),
        (4, 9),
        (5, 7),
        (7, 9),
        (9, 6),
        (6, 8),
        (8, 5),
    ];
    build_unweighted_csr(10, &edges, true).unwrap()
}

fn make_dodecahedron() -> CsrGraph<f64> {
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 0),
        (0, 5),
        (1, 7),
        (2, 9),
        (3, 11),
        (4, 13),
        (5, 6),
        (6, 7),
        (7, 8),
        (8, 9),
        (9, 10),
        (10, 11),
        (11, 12),
        (12, 13),
        (13, 14),
        (14, 5),
        (6, 15),
        (8, 16),
        (10, 17),
        (12, 18),
        (14, 19),
        (15, 16),
        (16, 17),
        (17, 18),
        (18, 19),
        (19, 15),
    ];
    build_unweighted_csr(20, &edges, true).unwrap()
}

fn make_grid(rows: usize, cols: usize) -> CsrGraph<f64> {
    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let u = r * cols + c;
            if c + 1 < cols {
                edges.push((u, u + 1));
            }
            if r + 1 < rows {
                edges.push((u, u + cols));
            }
        }
    }
    build_unweighted_csr(rows * cols, &edges, true).unwrap()
}

#[test]
fn verified_zero_alloc_bfs_dfs_and_shortest_paths() {
    let g = build_directed_csr(
        5,
        &[
            (0, 1, 2.0),
            (0, 2, 5.0),
            (1, 2, 1.0),
            (1, 3, 4.0),
            (2, 3, 1.0),
            (3, 4, 2.0),
        ],
    )
    .unwrap();
    let mut arena = OwnedByteArena::with_capacity(4096);
    let (mut bfs_d, mut bfs_p, mut bfs_o) = ([0; 5], [0; 5], [0; 5]);
    let (mut dfs_o, mut dfs_p) = ([0; 5], [0; 5]);
    let (mut dij_d, mut dij_p) = ([0.0; 5], [0; 5]);
    let (mut bf_d, mut bf_p) = ([0.0; 5], [0; 5]);
    let (mut ast_d, mut ast_p) = ([0.0; 5], [0; 5]);
    let (mut fw_d, mut ap_d) = ([0.0; 25], [0.0; 25]);

    let sv = g.as_structure_view();
    let wv = g.as_view();
    let ((visited_bfs, visited_dfs, astar_cost), metrics) = VerifiedEngine::run_verified(|| {
        let vb = bfs_into(sv, 0, &mut bfs_d, &mut bfs_p, &mut bfs_o, &mut arena).unwrap();
        let vd = dfs_into(sv, 0, &mut dfs_o, &mut dfs_p, &mut arena).unwrap();
        dijkstra_into(wv, 0, &mut dij_d, &mut dij_p, &mut arena).unwrap();
        bellman_ford_into(wv, 0, &mut bf_d, &mut bf_p, &mut arena).unwrap();
        let ac = astar_into(wv, 0, 4, |_| 0.0, &mut ast_d, &mut ast_p, &mut arena).unwrap();
        apsp_floyd_warshall_into(wv, &mut fw_d, &mut arena).unwrap();
        apsp_dijkstra_into(wv, &mut ap_d, &mut arena).unwrap();
        (vb, vd, ac)
    });

    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(visited_bfs, 5);
    assert_eq!(visited_dfs, 5);
    assert_eq!(bfs_d, [0, 1, 1, 2, 3]);
    assert!((dij_d[4] - 6.0).abs() < 1e-12);
    assert!((bf_d[4] - 6.0).abs() < 1e-12);
    assert!((astar_cost.unwrap() - 6.0).abs() < 1e-12);
    assert!((fw_d[4] - 6.0).abs() < 1e-12);
    assert!((ap_d[4] - 6.0).abs() < 1e-12);
}

#[test]
fn verified_zero_alloc_dinic_min_cost_flow_and_matching() {
    let cap_g = build_directed_csr(
        4,
        &[
            (0, 1, 3.0),
            (0, 2, 2.0),
            (1, 2, 1.0),
            (1, 3, 2.0),
            (2, 3, 3.0),
        ],
    )
    .unwrap();
    let costs = [1.0, 4.0, 1.0, 3.0, 1.0];
    let bip_row = [0, 2, 4, 5];
    let bip_col = [0, 1, 1, 2, 2];
    let bip = CsrStructureView::try_new(3, 3, &bip_row, &bip_col).unwrap();

    let need = dinic_workspace_bytes(4, 5)
        .max(min_cost_flow_workspace_bytes(4, 5))
        .max(bipartite_matching_workspace_bytes(3));
    let mut arena = OwnedByteArena::with_capacity(need + 512);
    let mut edge_flows = [0.0; 5];
    let (mut ml, mut mr) = ([0; 3], [0; 3]);

    let wv = cap_g.as_view();
    let ((max_flow, mcf, matched), metrics) = VerifiedEngine::run_verified(|| {
        let mf = dinic_max_flow_into(wv, 0, 3, Some(&mut edge_flows), &mut arena).unwrap();
        let mc = min_cost_max_flow_into(wv, &costs, 0, 3, None, &mut arena).unwrap();
        let bm = bipartite_matching_into(bip, &mut ml, &mut mr, &mut arena).unwrap();
        (mf, mc, bm)
    });

    assert_eq!(metrics.heap_allocations, 0);
    assert!((max_flow - 5.0).abs() < 1e-12);
    assert!((mcf.total_flow - 5.0).abs() < 1e-12);
    assert!((mcf.total_cost - 21.0).abs() < 1e-12);
    assert_eq!(matched, 3);
    assert_eq!(ml, [0, 1, 2]);
}

#[test]
fn verified_zero_alloc_mst_scc_condensation_topo_and_bridges() {
    let mst_g = build_undirected_csr_last_wins(
        4,
        &[
            (0, 1, 1.0),
            (1, 2, 2.0),
            (2, 3, 3.0),
            (0, 3, 10.0),
            (0, 2, 4.0),
        ],
    );
    let scc_g =
        build_unweighted_csr(5, &[(0, 1), (1, 0), (1, 2), (2, 3), (3, 2), (3, 4)], false).unwrap();
    let dag_g = build_unweighted_csr(4, &[(0, 1), (0, 2), (1, 3), (2, 3)], false).unwrap();
    let bridge_g =
        build_unweighted_csr(5, &[(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)], true).unwrap();

    let need = kruskal_workspace_bytes(4, mst_g.nnz())
        .max(sparse_tarjan_scc_workspace_bytes(5))
        .max(condensation_dag_workspace_bytes(5, 5))
        .max(topological_sort_workspace_bytes(4))
        .max(bridges_workspace_bytes(5));
    let mut arena = OwnedByteArena::with_capacity(need + 512);
    let mut mst_edges = [(0, 0, 0.0); 3];
    let mut comp_id = [0; 5];
    let mut dag_rp = [0; 6];
    let mut dag_ci = [0; 10];
    let mut topo = [0; 4];
    let mut bridges = [(0, 0); 5];

    let ((mst_res, num_scc, dag_e, topo_n, bridge_n), metrics) =
        VerifiedEngine::run_verified(|| {
            let mr = kruskal_mst_into(mst_g.as_view(), &mut mst_edges, &mut arena).unwrap();
            let nc = sparse_tarjan_scc_into(scc_g.as_structure_view(), &mut comp_id, &mut arena)
                .unwrap();
            let de = condensation_dag_into(
                scc_g.as_structure_view(),
                &comp_id,
                nc,
                &mut dag_rp,
                &mut dag_ci,
                &mut arena,
            )
            .unwrap();
            let tn =
                topological_sort_into(dag_g.as_structure_view(), &mut topo, &mut arena).unwrap();
            let bn =
                find_bridges_into(bridge_g.as_structure_view(), &mut bridges, &mut arena).unwrap();
            (mr, nc, de, tn, bn)
        });

    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(mst_res.num_edges, 3);
    assert_eq!(mst_res.num_components, 1);
    assert!((mst_res.total_weight - 6.0).abs() < 1e-12);
    assert_eq!(num_scc, 3);
    assert_eq!(comp_id[0], comp_id[1]);
    assert_eq!(comp_id[2], comp_id[3]);
    assert_eq!(dag_e, 2);
    assert_eq!(topo_n, 4);
    assert_eq!(topo[0], 0);
    assert_eq!(topo[3], 3);
    assert_eq!(bridge_n, 2);
}

#[test]
fn verified_zero_alloc_planarity_classic_graphs() {
    let k5 = make_complete_graph(5);
    let k33 = make_k33();
    let petersen = make_petersen();
    let k4 = make_complete_graph(4);
    let grid = make_grid(4, 4);
    let dodec = make_dodecahedron();
    let wheel = build_unweighted_csr(
        7,
        &[
            (0, 1),
            (0, 2),
            (0, 3),
            (0, 4),
            (0, 5),
            (0, 6),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 1),
        ],
        true,
    )
    .unwrap();

    let need = planarity_workspace_bytes(20, dodec.nnz());
    let mut arena = OwnedByteArena::with_capacity(need + 1024);

    let (results, metrics) = VerifiedEngine::run_verified(|| {
        [
            is_planar_into(k5.as_structure_view(), &mut arena).unwrap(),
            is_planar_into(k33.as_structure_view(), &mut arena).unwrap(),
            is_planar_into(petersen.as_structure_view(), &mut arena).unwrap(),
            is_planar_into(k4.as_structure_view(), &mut arena).unwrap(),
            is_planar_into(grid.as_structure_view(), &mut arena).unwrap(),
            is_planar_into(dodec.as_structure_view(), &mut arena).unwrap(),
            is_planar_into(wheel.as_structure_view(), &mut arena).unwrap(),
        ]
    });

    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(results, [false, false, false, true, true, true, true]);
}

#[test]
fn verified_zero_alloc_closeness_diameter_64_nodes_and_centrality() {
    let ring64 = make_ring_64();
    let star5 = build_unweighted_csr(5, &[(0, 1), (0, 2), (0, 3), (0, 4)], true).unwrap();
    let pr_g = build_unweighted_csr(4, &[(0, 1), (1, 2), (2, 0), (2, 3)], false).unwrap();

    let need = closeness_diameter_workspace_bytes(64)
        .max(brandes_unweighted_workspace_bytes(5, star5.nnz()))
        .max(brandes_weighted_workspace_bytes(5, star5.nnz()))
        .max(pagerank_workspace_bytes(4));
    let mut arena = OwnedByteArena::with_capacity(need + 1024);
    let mut closeness64 = [0.0; 64];
    let mut btw_u = [0.0; 5];
    let mut btw_w = [0.0; 5];
    let mut pr_out = [0.0; 4];

    let ((diam64, pr_rep), metrics) = VerifiedEngine::run_verified(|| {
        closeness_centrality_into(ring64.as_structure_view(), &mut closeness64, &mut arena)
            .unwrap();
        let d = graph_diameter_into(ring64.as_structure_view(), &mut arena).unwrap();
        brandes_betweenness_unweighted_into(
            star5.as_structure_view(),
            true,
            false,
            &mut btw_u,
            &mut arena,
        )
        .unwrap();
        brandes_betweenness_weighted_into(star5.as_view(), true, false, &mut btw_w, &mut arena)
            .unwrap();
        let pr = pagerank_into(
            pr_g.as_structure_view(),
            0.85,
            1e-12,
            200,
            &mut pr_out,
            &mut arena,
        )
        .unwrap();
        (d, pr)
    });

    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(diam64, Some(32));
    // On C_64, sum of distances from any vertex is 2*(1+..+31) + 32 = 1024, so C = 63 / 1024.
    let expected_c = 63.0 / 1024.0;
    for &c in &closeness64 {
        assert!((c - expected_c).abs() < 1e-12);
    }
    // On star S_5, center vertex 0 lies on all C(4,2)=6 pairs of leaves; leaves have 0.
    assert!((btw_u[0] - 6.0).abs() < 1e-12);
    assert!((btw_w[0] - 6.0).abs() < 1e-12);
    assert!(btw_u[1..].iter().all(|&x| x.abs() < 1e-12));
    assert!(pr_rep.converged);
    let pr_sum: f64 = pr_out.iter().sum();
    assert!((pr_sum - 1.0).abs() < 1e-10);
}

#[cfg(feature = "linalg")]
#[test]
fn verified_zero_alloc_laplacian_fiedler_path_and_complete() {
    // Path graph P_4 has analytical Laplacian eigenvalues 0, 2 - sqrt(2), 2, 2 + sqrt(2).
    let p4 = build_unweighted_csr(4, &[(0, 1), (1, 2), (2, 3)], true).unwrap();
    let need = laplacian_spectral_workspace_bytes(4);
    let mut arena = OwnedByteArena::with_capacity(need + 1024);
    let mut fvec = [0.0; 4];

    let (res, metrics) = VerifiedEngine::run_verified(|| {
        laplacian_fiedler_into(p4.as_view(), &mut fvec, &mut arena).unwrap()
    });

    assert_eq!(metrics.heap_allocations, 0);
    assert!(res.lambda_min.abs() < 1e-10);
    let expected_lambda2 = 2.0 - core::f64::consts::SQRT_2;
    assert!((res.algebraic_connectivity - expected_lambda2).abs() < 1e-9);
    assert!((res.lambda_max - (2.0 + core::f64::consts::SQRT_2)).abs() < 1e-9);
    // Fiedler vector on P_4 is strictly monotonic across 0..3.
    assert!(fvec[0] > fvec[1] && fvec[1] > fvec[2] && fvec[2] > fvec[3]);
}

#[test]
fn verified_zero_alloc_weighted_brandes_zero_and_tiny_weight_guards() {
    let self_loop = build_undirected_csr_last_wins(3, &[(0, 0, 0.0), (0, 1, 1.0), (1, 2, 1.0)]);
    let tiny = build_undirected_csr_last_wins(3, &[(0, 1, 1e-13), (1, 2, 1e-13)]);
    let zero_edge = build_undirected_csr_last_wins(4, &[(0, 1, 1.0), (1, 2, 0.0), (2, 3, 1.0)]);
    let zero_diamond =
        build_directed_csr(4, &[(0, 1, 0.0), (0, 2, 0.0), (1, 3, 0.0), (2, 3, 0.0)]).unwrap();

    let need = brandes_weighted_workspace_bytes(3, self_loop.nnz())
        .max(brandes_weighted_workspace_bytes(3, tiny.nnz()))
        .max(brandes_weighted_workspace_bytes(4, zero_edge.nnz()))
        .max(brandes_weighted_workspace_bytes(4, zero_diamond.nnz()));
    let mut arena = OwnedByteArena::with_capacity(need);
    let (mut b_loop, mut b_tiny, mut b_zero, mut b_diam) = ([0.0; 3], [0.0; 3], [0.0; 4], [0.0; 4]);

    let ((), metrics) = VerifiedEngine::run_verified(|| {
        brandes_betweenness_weighted_into(
            self_loop.as_view(),
            true,
            false,
            &mut b_loop,
            &mut arena,
        )
        .unwrap();
        brandes_betweenness_weighted_into(tiny.as_view(), true, false, &mut b_tiny, &mut arena)
            .unwrap();
        brandes_betweenness_weighted_into(
            zero_edge.as_view(),
            true,
            false,
            &mut b_zero,
            &mut arena,
        )
        .unwrap();
        brandes_betweenness_weighted_into(
            zero_diamond.as_view(),
            false,
            false,
            &mut b_diam,
            &mut arena,
        )
        .unwrap();
    });

    assert_eq!(metrics.heap_allocations, 0);
    for (got, exp) in b_loop.iter().zip([0.0, 1.0, 0.0]) {
        assert!((got - exp).abs() < 1e-12, "self_loop: {b_loop:?}");
    }
    for (got, exp) in b_tiny.iter().zip([0.0, 1.0, 0.0]) {
        assert!((got - exp).abs() < 1e-12, "tiny: {b_tiny:?}");
    }
    for (got, exp) in b_zero.iter().zip([0.0, 2.0, 2.0, 0.0]) {
        assert!((got - exp).abs() < 1e-12, "zero_edge: {b_zero:?}");
    }
    for (got, exp) in b_diam.iter().zip([0.0, 0.5, 0.5, 0.0]) {
        assert!((got - exp).abs() < 1e-12, "zero_diamond: {b_diam:?}");
    }
}

#[test]
fn verified_zero_alloc_dfs_undirected_4_cycle_spanning_tree() {
    let cycle = build_unweighted_csr(4, &[(0, 1), (1, 2), (2, 3), (3, 0)], true).unwrap();
    let mut arena = OwnedByteArena::with_capacity(dfs_workspace_bytes(4));
    let mut order = [NO_VERTEX; 4];
    let mut parent = [0usize; 4];

    let (visited, metrics) = VerifiedEngine::run_verified(|| {
        dfs_into(
            cycle.as_structure_view(),
            0,
            &mut order,
            &mut parent,
            &mut arena,
        )
        .unwrap()
    });

    assert_eq!(metrics.heap_allocations, 0);
    assert_eq!(visited, 4);
    assert_eq!(order, [0, 1, 2, 3]);
    assert_eq!(parent, [NO_VERTEX, 0, 1, 2]);
}
