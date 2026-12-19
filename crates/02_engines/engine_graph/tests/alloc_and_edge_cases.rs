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
