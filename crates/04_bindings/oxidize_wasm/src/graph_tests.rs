// [cite:engine_graph]
use super::*;
use engine_graph::NO_VERTEX;

#[test]
fn wasm_graph_workspace_solves_shortest_paths_flow_scc_matching_and_centrality() {
    let mut ws = WasmGraphWorkspace::try_new(16, 64).expect("workspace");
    assert_eq!(ws.max_nodes(), 16);
    assert_eq!(ws.max_edges(), 64);

    // 0 -> 1 (1.5), 0 -> 2 (5.0), 1 -> 2 (2.0)
    let row_ptr = [0, 2, 3, 3];
    let col_ind = [1, 2, 2];
    let weights = [1.5, 5.0, 2.0];
    let (mut dist, mut parent) = ([0.0; 3], [0; 3]);
    ws.dijkstra(3, &row_ptr, &col_ind, &weights, 0, &mut dist, &mut parent)
        .expect("dijkstra");
    assert!((dist[2] - 3.5).abs() < 1e-12);
    assert_eq!(parent[2], 1);

    // Dinic max flow: 0->1(3), 0->2(2), 1->2(1), 1->3(2), 2->3(3) => 5.0
    let f_rp = [0, 2, 4, 5, 5];
    let f_ci = [1, 2, 2, 3, 3];
    let f_cap = [3.0, 2.0, 1.0, 2.0, 3.0];
    let flow = ws
        .dinic_max_flow(4, &f_rp, &f_ci, &f_cap, 0, 3)
        .expect("dinic");
    assert!((flow - 5.0).abs() < 1e-12);

    // Tarjan SCC: 0 <-> 1, 1 -> 2 => 2 components
    let s_rp = [0, 1, 3, 3];
    let s_ci = [1, 0, 2];
    let mut comp = [0; 3];
    let n_scc = ws
        .sparse_tarjan_scc(3, &s_rp, &s_ci, &mut comp)
        .expect("scc");
    assert_eq!(n_scc, 2);
    assert_eq!(comp[0], comp[1]);
    assert_ne!(comp[0], comp[2]);

    // Bipartite matching: L0->{R0,R1}, L1->{R0} => size 2
    let b_rp = [0, 2, 3];
    let b_ci = [0, 1, 0];
    let mut match_l = [NO_VERTEX; 2];
    let mut match_r = [NO_VERTEX; 2];
    let matched = ws
        .bipartite_matching(2, 2, &b_rp, &b_ci, &mut match_l, &mut match_r)
        .expect("matching");
    assert_eq!(matched, 2);

    // Brandes betweenness on undirected path 0 - 1 - 2: vertex 1 has betweenness 1.0
    let p_rp = [0, 1, 3, 4];
    let p_ci = [1, 0, 2, 1];
    let mut bc = [0.0; 3];
    ws.brandes_betweenness_unweighted(3, &p_rp, &p_ci, true, false, &mut bc)
        .expect("brandes");
    assert!((bc[1] - 1.0).abs() < 1e-12);
    assert_eq!(ws.graph_diameter(3, &p_rp, &p_ci).expect("diam"), Some(2));

    // PageRank on 3-cycle
    let c_rp = [0, 1, 2, 3];
    let c_ci = [1, 2, 0];
    let mut ranks = [0.0; 3];
    let iters = ws
        .pagerank(3, &c_rp, &c_ci, 0.85, 100, 1e-10, &mut ranks)
        .expect("pagerank");
    assert!(iters >= 1);
    assert!((ranks[0] - 1.0 / 3.0).abs() < 1e-6);
}

#[test]
fn wasm_graph_workspace_bfs_populates_order_parent_and_dist() {
    let mut ws = WasmGraphWorkspace::try_new(8, 16).expect("workspace");
    // 3-cycle 0 -> 1 -> 2 -> 0 starting at vertex 1:
    // order = [1, 2, 0], dist = [2, 0, 1], parent = [2, NO_VERTEX, 1]
    let c_rp = [0, 1, 2, 3];
    let c_ci = [1, 2, 0];
    let (mut order, mut bfs_parent, mut bfs_dist) = ([0; 3], [0; 3], [0; 3]);
    let visited = ws
        .bfs(
            3,
            &c_rp,
            &c_ci,
            1,
            &mut order,
            &mut bfs_parent,
            &mut bfs_dist,
        )
        .expect("bfs");
    assert_eq!(visited, 3);
    assert_eq!(order, [1, 2, 0]);
    assert_eq!(bfs_dist, [2, 0, 1]);
    assert_eq!(bfs_parent, [2, NO_VERTEX, 1]);
}
