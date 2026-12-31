// [cite:engine_graph]
//! Edge-case, negative-cycle, disconnected-graph, parallel-edge, and diagnostic tests for `engine_graph`.

use engine_graph::*;
use math_memory::OwnedByteArena;

#[test]
fn bellman_ford_and_floyd_warshall_detect_negative_cycles() {
    let g = build_directed_csr(3, &[(0, 1, 1.0), (1, 2, -3.0), (2, 0, 1.0)]).unwrap();
    let mut arena = OwnedByteArena::with_capacity(512);
    let (mut dist, mut parent) = ([0.0; 3], [0; 3]);
    let mut fw = [0.0; 9];

    assert_eq!(
        bellman_ford_into(g.as_view(), 0, &mut dist, &mut parent, &mut arena),
        Err(GraphError::NegativeCycle)
    );
    assert_eq!(
        apsp_floyd_warshall_into(g.as_view(), &mut fw, &mut arena),
        Err(GraphError::NegativeCycle)
    );
}

#[test]
fn dijkstra_rejects_negative_weight_and_topo_rejects_cycle() {
    let neg = build_directed_csr(2, &[(0, 1, -1.0)]).unwrap();
    let cyc = build_unweighted_csr(3, &[(0, 1), (1, 2), (2, 0)], false).unwrap();
    let mut arena = OwnedByteArena::with_capacity(1024);
    let (mut dist, mut parent, mut order) = ([0.0; 2], [0; 2], [0; 3]);

    assert!(matches!(
        dijkstra_into(neg.as_view(), 0, &mut dist, &mut parent, &mut arena),
        Err(GraphError::NegativeWeight { .. })
    ));
    assert_eq!(
        topological_sort_into(cyc.as_structure_view(), &mut order, &mut arena),
        Err(GraphError::CycleDetected)
    );
}

#[test]
fn bridges_ignore_parallel_edges_and_diameter_handles_disconnected() {
    // 0-1 has two parallel edges (not a bridge); 1-2 is a single bridge.
    let row_ptr = [0, 2, 5, 6];
    let col_ind = [1, 1, 0, 0, 2, 1];
    let g = CsrStructureView::try_new(3, 3, &row_ptr, &col_ind).unwrap();
    let mut arena = OwnedByteArena::with_capacity(1024);
    let mut bridges = [(0, 0); 4];
    let n_bridges = find_bridges_into(g, &mut bridges, &mut arena).unwrap();
    assert_eq!(n_bridges, 1);
    assert_eq!(bridges[0], (1, 2));

    let disc = build_unweighted_csr(4, &[(0, 1), (2, 3)], true).unwrap();
    assert_eq!(
        graph_diameter_into(disc.as_structure_view(), &mut arena).unwrap(),
        None
    );
    let mut close = [0.0; 4];
    closeness_centrality_into(disc.as_structure_view(), &mut close, &mut arena).unwrap();
    for &c in &close {
        assert!((c - (1.0 / 3.0)).abs() < 1e-12);
    }
}

#[test]
fn min_cost_flow_with_negative_initial_cost_and_flow_cap() {
    // 0 -> 1 (cap 2, cost -3), 1 -> 2 (cap 2, cost 1), 0 -> 2 (cap 2, cost 5)
    let cap = build_directed_csr(3, &[(0, 1, 2.0), (0, 2, 2.0), (1, 2, 2.0)]).unwrap();
    let costs = [-3.0, 5.0, 1.0];
    let mut arena = OwnedByteArena::with_capacity(min_cost_flow_workspace_bytes(3, 3) + 512);
    let res = min_cost_max_flow_into(cap.as_view(), &costs, 0, 2, Some(3.0), &mut arena).unwrap();
    assert!((res.total_flow - 3.0).abs() < 1e-12);
    // 2 units via 0->1->2 at cost -2 each (-4), 1 unit via 0->2 at cost 5 => total +1.
    assert!((res.total_cost - 1.0).abs() < 1e-12);
}

#[test]
fn planarity_handles_disconnected_and_articulation_nonplanar_blocks() {
    // Disjoint union of K_4 (planar) and K_5 (non-planar) => non-planar.
    let mut edges = Vec::new();
    for u in 0..4 {
        for v in (u + 1)..4 {
            edges.push((u, v));
        }
    }
    for u in 4..9 {
        for v in (u + 1)..9 {
            edges.push((u, v));
        }
    }
    // Connect the two blocks via an articulation bridge (3, 4).
    edges.push((3, 4));
    let g = build_unweighted_csr(9, &edges, true).unwrap();
    let mut arena = OwnedByteArena::with_capacity(planarity_workspace_bytes(9, g.nnz()) + 512);
    assert!(!is_planar_into(g.as_structure_view(), &mut arena).unwrap());
}

#[test]
fn dfs_handles_disconnected_and_single_vertex_graphs() {
    let single = build_unweighted_csr(1, &[], true).unwrap();
    let mut arena = OwnedByteArena::with_capacity(dfs_workspace_bytes(1));
    let mut order1 = [NO_VERTEX; 1];
    let mut parent1 = [0usize; 1];
    let v1 = dfs_into(
        single.as_structure_view(),
        0,
        &mut order1,
        &mut parent1,
        &mut arena,
    )
    .unwrap();
    assert_eq!(v1, 1);
    assert_eq!(order1, [0]);
    assert_eq!(parent1, [NO_VERTEX]);

    let disc = build_unweighted_csr(5, &[(0, 1), (1, 2), (2, 0), (3, 4)], true).unwrap();
    let mut arena5 = OwnedByteArena::with_capacity(dfs_workspace_bytes(5));
    let mut order5 = [NO_VERTEX; 5];
    let mut parent5 = [0usize; 5];
    let v5 = dfs_into(
        disc.as_structure_view(),
        0,
        &mut order5,
        &mut parent5,
        &mut arena5,
    )
    .unwrap();
    assert_eq!(v5, 3);
    assert_eq!(&order5[..3], &[0, 1, 2]);
    assert_eq!(parent5, [NO_VERTEX, 0, 1, NO_VERTEX, NO_VERTEX]);
}

#[test]
fn weighted_brandes_distinguishes_tiny_weight_paths_at_1e_13_scale() {
    // Shortest path 0 -> 1 -> 2 has weight 2e-13; direct edge 0 -> 2 has weight 3e-13.
    let g = build_directed_csr(3, &[(0, 1, 1e-13), (1, 2, 1e-13), (0, 2, 3e-13)]).unwrap();
    let mut arena = OwnedByteArena::with_capacity(brandes_weighted_workspace_bytes(3, g.nnz()));
    let mut btw = [0.0; 3];
    brandes_betweenness_weighted_into(g.as_view(), false, false, &mut btw, &mut arena).unwrap();
    assert!(btw[0].abs() < 1e-12);
    assert!((btw[1] - 1.0).abs() < 1e-12, "btw = {btw:?}");
    assert!(btw[2].abs() < 1e-12);
}

#[test]
fn bellman_ford_and_floyd_warshall_reject_extreme_negative_cycle_overflow() {
    let g = build_directed_csr(3, &[(0, 1, -1e308), (1, 2, -1e308), (2, 0, -1e308)]).unwrap();
    let mut arena = OwnedByteArena::with_capacity(512);
    let (mut dist, mut parent) = ([0.0; 3], [0; 3]);
    let mut fw = [0.0; 9];

    assert!(matches!(
        bellman_ford_into(g.as_view(), 0, &mut dist, &mut parent, &mut arena),
        Err(GraphError::NumericalInstability { .. })
    ));
    assert!(matches!(
        apsp_floyd_warshall_into(g.as_view(), &mut fw, &mut arena),
        Err(GraphError::NumericalInstability { .. })
    ));
}

#[test]
fn min_cost_flow_rejects_extreme_negative_cycle_and_cost_overflow() {
    let neg_cap = build_directed_csr(3, &[(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)]).unwrap();
    let neg_costs = [-1e308, -1e308, -1e308];
    let mut arena = OwnedByteArena::with_capacity(min_cost_flow_workspace_bytes(3, 3) + 512);
    assert!(matches!(
        min_cost_max_flow_into(neg_cap.as_view(), &neg_costs, 0, 2, None, &mut arena),
        Err(GraphError::NumericalInstability { .. })
    ));

    let pos_cap = build_directed_csr(3, &[(0, 1, 1.0), (1, 2, 1.0)]).unwrap();
    let pos_costs = [1e308, 1e308];
    assert!(matches!(
        min_cost_max_flow_into(pos_cap.as_view(), &pos_costs, 0, 2, None, &mut arena),
        Err(GraphError::NumericalInstability { .. })
    ));
}

#[test]
fn weighted_brandes_rejects_overflow_and_preserves_near_max_symmetry() {
    let overflow_diamond = build_directed_csr(
        4,
        &[(0, 1, 1e308), (1, 2, 1e308), (0, 3, 1e308), (3, 2, 1e308)],
    )
    .unwrap();
    let mut arena =
        OwnedByteArena::with_capacity(brandes_weighted_workspace_bytes(4, overflow_diamond.nnz()));
    let mut btw = [0.0; 4];
    assert!(matches!(
        brandes_betweenness_weighted_into(
            overflow_diamond.as_view(),
            false,
            false,
            &mut btw,
            &mut arena
        ),
        Err(GraphError::NumericalInstability { .. })
    ));

    // Finite symmetric diamond near f64::MAX (path sum = 0.8 * f64::MAX < f64::MAX).
    let w = 0.4 * f64::MAX;
    let finite_diamond =
        build_directed_csr(4, &[(0, 1, w), (1, 2, w), (0, 3, w), (3, 2, w)]).unwrap();
    brandes_betweenness_weighted_into(finite_diamond.as_view(), false, false, &mut btw, &mut arena)
        .unwrap();
    assert!(btw[0].abs() < 1e-12);
    assert!((btw[1] - 0.5).abs() < 1e-12, "btw = {btw:?}");
    assert!(btw[2].abs() < 1e-12);
    assert!((btw[3] - 0.5).abs() < 1e-12, "btw = {btw:?}");
}
