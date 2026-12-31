//! Integration tests for graph theory.
use pure_math::pure_math::graph_theory::{
    GraphTheoryError,
    graph::{EdgeRef, Graph, NodeIndex},
    layout::{circular_layout, force_directed_layout, grid_layout, try_force_directed_layout},
    parameters::{
        degree::degeneracy,
        modulator::vertex_cover,
        network_metrics::{
            checked_diameter, closeness_centrality, clustering_coefficients, degree_centrality,
            diameter,
        },
        treewidth::treewidth,
    },
};
use verified_engine::allocator::VerifiedAllocator;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
#[verified_engine::verified]
fn test_degeneracy_k5() {
    // Create a K5 graph (a clique of 5 vertices).
    // The degeneracy of a K5 graph is 4.
    let mut g: Graph<(), ()> = Graph::new();
    let nodes: Vec<NodeIndex> = (0..5).map(|_| g.add_node(())).collect();

    for i in 0..5 {
        for j in (i + 1)..5 {
            g.add_edge(nodes[i], nodes[j], ());
        }
    }
    assert_eq!(degeneracy(&g), 4);
}

#[test]
#[verified_engine::verified]
fn test_degeneracy_path() {
    // Create a path graph P5: 0 -- 1 -- 2 -- 3 -- 4
    // The degeneracy of a path graph is 1.
    let mut g: Graph<(), ()> = Graph::new();
    let nodes: Vec<NodeIndex> = (0..5).map(|_| g.add_node(())).collect();
    g.add_edge(nodes[0], nodes[1], ());
    g.add_edge(nodes[1], nodes[2], ());
    g.add_edge(nodes[2], nodes[3], ());
    g.add_edge(nodes[3], nodes[4], ());
    assert_eq!(degeneracy(&g), 1);
}

#[test]
#[verified_engine::verified]
fn test_degeneracy_empty() {
    let g: Graph<(), ()> = Graph::new();
    assert_eq!(degeneracy(&g), 0);
}

#[test]
#[verified_engine::verified]
fn test_vertex_cover() {
    // Create a star graph with a center and 3 leaves.
    // The minimum vertex cover is {center}, size 1.
    let mut g: Graph<(), ()> = Graph::new();
    let center = g.add_node(());
    let n1 = g.add_node(());
    let n2 = g.add_node(());
    let n3 = g.add_node(());
    g.add_edge(center, n1, ());
    g.add_edge(center, n2, ());
    g.add_edge(center, n3, ());

    let cover = vertex_cover(&g);

    // Verify that it is a valid vertex cover.
    for edge in g.graph.edge_references() {
        let u = edge.source();
        let v = edge.target();
        assert!(cover.contains(&u) || cover.contains(&v));
    }
}

#[test]
#[verified_engine::verified]
fn test_treewidth_exact_families_and_zero_allocation() {
    use pure_math::pure_math::graph_theory::parameters::treewidth::{
        TreewidthScratch, treewidth_in_place,
    };
    use verified_engine::engine::VerifiedEngine;

    // Empty and edgeless graphs -> 0
    let g_empty: Graph<(), ()> = Graph::new();
    assert_eq!(treewidth(&g_empty), 0);
    let mut g_edgeless: Graph<(), ()> = Graph::new();
    for _ in 0..4 {
        g_edgeless.add_node(());
    }
    assert_eq!(treewidth(&g_edgeless), 0);

    // Non-trivial trees -> 1
    let mut tree: Graph<(), ()> = Graph::new();
    let tn: Vec<_> = (0..6).map(|_| tree.add_node(())).collect();
    tree.add_edge(tn[0], tn[1], ());
    tree.add_edge(tn[0], tn[2], ());
    tree.add_edge(tn[1], tn[3], ());
    tree.add_edge(tn[1], tn[4], ());
    tree.add_edge(tn[2], tn[5], ());
    assert_eq!(treewidth(&tree), 1);

    // Cycle C_5 -> 2
    let mut c5: Graph<(), ()> = Graph::new();
    let cn: Vec<_> = (0..5).map(|_| c5.add_node(())).collect();
    for i in 0..5 {
        c5.add_edge(cn[i], cn[(i + 1) % 5], ());
    }
    assert_eq!(treewidth(&c5), 2);

    // Complete graph K_4 -> 3
    let mut k4: Graph<(), ()> = Graph::new();
    let kn: Vec<_> = (0..4).map(|_| k4.add_node(())).collect();
    for i in 0..4 {
        for j in (i + 1)..4 {
            k4.add_edge(kn[i], kn[j], ());
        }
    }
    assert_eq!(treewidth(&k4), 3);

    // Wheel graph W_7 (center + 6-ring) -> 3
    let mut w7: Graph<(), ()> = Graph::new();
    let wn: Vec<_> = (0..7).map(|_| w7.add_node(())).collect();
    for i in 1..=6 {
        w7.add_edge(wn[0], wn[i], ());
        w7.add_edge(wn[i], wn[if i == 6 { 1 } else { i + 1 }], ());
    }
    let (tw_w7, _) = VerifiedEngine::run_verified(|| treewidth(&w7));
    assert_eq!(tw_w7, 3);

    // 30-vertex path (|V| > 24 min-fill fallback) -> 1 with zero post-init allocations
    let mut p30: Graph<(), ()> = Graph::new();
    let pn: Vec<_> = (0..30).map(|_| p30.add_node(())).collect();
    for i in 0..29 {
        p30.add_edge(pn[i], pn[i + 1], ());
    }
    let mut scratch = TreewidthScratch::with_capacity(30);
    let (tw_p30, _) = VerifiedEngine::run_verified(|| treewidth_in_place(&p30, &mut scratch));
    assert_eq!(tw_p30, 1);
}

#[test]
#[verified_engine::verified]
fn test_treewidth_beyond_degeneracy_petersen_and_grid4x4() {
    use verified_engine::engine::VerifiedEngine;

    // Petersen graph: 10 vertices, 3-regular (degeneracy == 3), exact treewidth == 4.
    let mut petersen: Graph<(), ()> = Graph::new();
    let v: Vec<_> = (0..10).map(|_| petersen.add_node(())).collect();
    for i in 0..5 {
        petersen.add_edge(v[i], v[(i + 1) % 5], ());
        petersen.add_edge(v[i], v[i + 5], ());
        petersen.add_edge(v[5 + i], v[5 + ((i + 2) % 5)], ());
    }
    assert_eq!(degeneracy(&petersen), 3);
    let (tw_petersen, _) = VerifiedEngine::run_verified(|| treewidth(&petersen));
    assert_eq!(tw_petersen, 4);

    // 4x4 grid: 16 vertices, degeneracy == 2, exact treewidth == 4.
    let mut grid: Graph<(), ()> = Graph::new();
    let gv: Vec<_> = (0..16).map(|_| grid.add_node(())).collect();
    for r in 0..4 {
        for c in 0..4 {
            let idx = r * 4 + c;
            if c + 1 < 4 {
                grid.add_edge(gv[idx], gv[idx + 1], ());
            }
            if r + 1 < 4 {
                grid.add_edge(gv[idx], gv[idx + 4], ());
            }
        }
    }
    let (tw_grid, _) = VerifiedEngine::run_verified(|| treewidth(&grid));
    assert_eq!(tw_grid, 4);
}

#[test]
#[verified_engine::verified]
fn test_circular_layout() {
    let bounds = (0.0, 0.0, 200.0, 200.0);

    // Empty graph
    let g_empty: Graph<(), ()> = Graph::new();
    let res_empty = circular_layout(&g_empty, bounds);
    assert!(res_empty.is_empty());

    // Single node
    let mut g_single: Graph<(), ()> = Graph::new();
    let n_single = g_single.add_node(());
    let res_single = circular_layout(&g_single, bounds);
    assert_eq!(res_single.len(), 1);
    let pos_single = res_single[&n_single];
    assert!((pos_single.0 - 100.0).abs() < 1e-4);
    assert!((pos_single.1 - 100.0).abs() < 1e-4);

    // 5 nodes
    let mut g_multi: Graph<(), ()> = Graph::new();
    let nodes: Vec<_> = (0..5).map(|_| g_multi.add_node(())).collect();
    let res_multi = circular_layout(&g_multi, bounds);
    assert_eq!(res_multi.len(), 5);

    // Verify all nodes are within bounds and non-overlapping
    for i in 0..nodes.len() {
        let p_i = res_multi[&nodes[i]];
        assert!(p_i.0 >= 0.0 && p_i.0 <= 200.0);
        assert!(p_i.1 >= 0.0 && p_i.1 <= 200.0);

        for j in (i + 1)..nodes.len() {
            let p_j = res_multi[&nodes[j]];
            let dist = ((p_i.0 - p_j.0).powi(2) + (p_i.1 - p_j.1).powi(2)).sqrt();
            assert!(dist > 1.0, "Nodes should not overlap");
        }
    }
}

#[test]
#[verified_engine::verified]
fn test_grid_layout() {
    let bounds = (0.0, 0.0, 300.0, 300.0);

    // Empty graph
    let g_empty: Graph<(), ()> = Graph::new();
    assert!(grid_layout(&g_empty, bounds).is_empty());

    // Single node
    let mut g_single: Graph<(), ()> = Graph::new();
    let n_single = g_single.add_node(());
    let res_single = grid_layout(&g_single, bounds);
    assert_eq!(res_single.len(), 1);
    assert!(res_single.contains_key(&n_single));

    // 6 nodes (grid layout 3x2)
    let mut g_multi: Graph<(), ()> = Graph::new();
    let nodes: Vec<_> = (0..6).map(|_| g_multi.add_node(())).collect();
    let res_multi = grid_layout(&g_multi, bounds);
    assert_eq!(res_multi.len(), 6);

    for i in 0..nodes.len() {
        let p_i = res_multi[&nodes[i]];
        assert!(p_i.0 >= 0.0 && p_i.0 <= 300.0);
        assert!(p_i.1 >= 0.0 && p_i.1 <= 300.0);

        for j in (i + 1)..nodes.len() {
            let p_j = res_multi[&nodes[j]];
            let dist = ((p_i.0 - p_j.0).powi(2) + (p_i.1 - p_j.1).powi(2)).sqrt();
            assert!(dist > 1.0, "Grid nodes should not overlap");
        }
    }
}

#[test]
#[verified_engine::verified]
fn test_force_directed_layout() {
    let bounds = (0.0, 0.0, 400.0, 400.0);

    // Empty graph
    let g_empty: Graph<(), ()> = Graph::new();
    assert!(force_directed_layout(&g_empty, bounds, 50).is_empty());

    // Triangle + 1 disconnected node
    let mut g: Graph<(), ()> = Graph::new();
    let n0 = g.add_node(());
    let n1 = g.add_node(());
    let n2 = g.add_node(());
    let n3 = g.add_node(());

    g.add_edge(n0, n1, ());
    g.add_edge(n1, n2, ());
    g.add_edge(n2, n0, ());

    let res = force_directed_layout(&g, bounds, 50);
    assert_eq!(res.len(), 4);

    let nodes = [n0, n1, n2, n3];
    for i in 0..nodes.len() {
        let p_i = res[&nodes[i]];
        assert!(p_i.0.is_finite() && p_i.1.is_finite());
        assert!(p_i.0 >= 0.0 && p_i.0 <= 400.0);
        assert!(p_i.1 >= 0.0 && p_i.1 <= 400.0);

        for j in (i + 1)..nodes.len() {
            let p_j = res[&nodes[j]];
            let dist = ((p_i.0 - p_j.0).powi(2) + (p_i.1 - p_j.1).powi(2)).sqrt();
            assert!(dist > 0.1, "Force directed nodes should not overlap");
        }
    }

    // Single node graph
    let mut g_single: Graph<(), ()> = Graph::new();
    let single_node = g_single.add_node(());
    let res_single = force_directed_layout(&g_single, bounds, 50);
    assert_eq!(res_single.len(), 1);
    assert!((res_single[&single_node].0 - 200.0).abs() < 1e-4);
    assert!((res_single[&single_node].1 - 200.0).abs() < 1e-4);

    // Zero iterations (returns initial circular layout)
    let res_zero = force_directed_layout(&g, bounds, 0);
    assert_eq!(res_zero.len(), 4);
    for n in &nodes {
        assert!(res_zero.contains_key(n));
    }

    // Graph with self-loop and multi-edge
    let mut g_complex: Graph<(), ()> = Graph::new();
    let ca = g_complex.add_node(());
    let cb = g_complex.add_node(());
    g_complex.add_edge(ca, ca, ()); // self loop
    g_complex.add_edge(ca, cb, ()); // multi edge 1
    g_complex.add_edge(ca, cb, ()); // multi edge 2
    let res_complex = force_directed_layout(&g_complex, bounds, 30);
    assert_eq!(res_complex.len(), 2);
    let pa = res_complex[&ca];
    let pb = res_complex[&cb];
    assert!(pa.0.is_finite() && pa.1.is_finite());
    assert!(pb.0.is_finite() && pb.1.is_finite());
    let dist = ((pa.0 - pb.0).powi(2) + (pa.1 - pb.1).powi(2)).sqrt();
    assert!(dist > 0.1, "Nodes should not overlap");
}

#[test]
#[verified_engine::verified]
fn test_force_directed_layout_unit_narrow_inverted_and_non_finite_bounds() {
    let mut g: Graph<(), ()> = Graph::new();
    let n0 = g.add_node(());
    let n1 = g.add_node(());
    let n2 = g.add_node(());
    g.add_edge(n0, n1, ());
    g.add_edge(n1, n2, ());

    for valid_bounds in [
        (0.0, 0.0, 1.0, 1.0),
        (10.0, 20.0, 22.0, 32.0),
        (5.0, 5.0, 5.0, 5.0),
    ] {
        let checked = try_force_directed_layout(&g, valid_bounds, 40).expect("valid bounds");
        let fallback = force_directed_layout(&g, valid_bounds, 40);
        assert_eq!(checked.len(), 3);
        assert_eq!(fallback.len(), 3);
        for &(x, y) in checked.values().chain(fallback.values()) {
            assert!(x.is_finite() && y.is_finite());
            assert!(x >= valid_bounds.0 && x <= valid_bounds.2);
            assert!(y >= valid_bounds.1 && y <= valid_bounds.3);
        }
    }

    for bad_bounds in [
        (100.0, 80.0, 10.0, 5.0),
        (f32::NAN, 0.0, 100.0, 100.0),
        (0.0, 0.0, f32::INFINITY, 100.0),
    ] {
        assert!(matches!(
            try_force_directed_layout(&g, bad_bounds, 30),
            Err(GraphTheoryError::InvalidLayoutBounds { .. })
        ));
        let sanitized = force_directed_layout(&g, bad_bounds, 30);
        assert_eq!(sanitized.len(), 3);
        for &(x, y) in sanitized.values() {
            assert!(x.is_finite() && y.is_finite());
        }
    }
}

#[test]
#[verified_engine::verified]
fn test_disconnected_multigraph_invariants_and_checked_diameter() {
    let mut g: Graph<(), ()> = Graph::new();
    let n: Vec<NodeIndex> = (0..6).map(|_| g.add_node(())).collect();
    // Component 1: triangle {0, 1, 2} with self-loops and 4x parallel multiedges.
    for _ in 0..4 {
        g.add_edge(n[0], n[1], ());
    }
    g.add_edge(n[1], n[2], ());
    g.add_edge(n[2], n[0], ());
    g.add_edge(n[0], n[0], ());
    g.add_edge(n[1], n[1], ());
    // Component 2: dyad {3, 4} with triple multiedges; Component 3: isolated {5} with self-loop.
    for _ in 0..3 {
        g.add_edge(n[3], n[4], ());
    }
    g.add_edge(n[5], n[5], ());

    let deg_k = degeneracy(&g);
    let tw = treewidth(&g);
    assert_eq!(deg_k, 2);
    assert_eq!(tw, 2);
    assert!(deg_k <= tw);
    assert_eq!(checked_diameter(&g), None);
    assert_eq!(diameter(&g), 1);

    let deg_cent = degree_centrality(&g);
    let close_cent = closeness_centrality(&g);
    let clust_coeff = clustering_coefficients(&g);
    for idx in &n {
        for map in [&deg_cent, &close_cent, &clust_coeff] {
            let v = map[idx];
            assert!(v.is_finite() && (0.0..=1.0).contains(&v));
        }
    }
    assert!((deg_cent[&n[0]] - 0.4).abs() < 1e-12);
    assert!((clust_coeff[&n[0]] - 1.0).abs() < 1e-12);
    assert!((close_cent[&n[0]] - 0.4).abs() < 1e-12);
    assert!((close_cent[&n[3]] - 0.2).abs() < 1e-12);
    assert_eq!(close_cent[&n[5]], 0.0);
}

#[test]
#[verified_engine::verified]
fn test_checked_diameter_and_diameter_zero_allocation_64_nodes() {
    use verified_engine::engine::VerifiedEngine;

    let mut path: Graph<(), ()> = Graph::new();
    let nodes: Vec<NodeIndex> = (0..64).map(|_| path.add_node(())).collect();
    for i in 0..63 {
        path.add_edge(nodes[i], nodes[i + 1], ());
    }
    let (cd, _) = VerifiedEngine::run_verified(|| checked_diameter(&path));
    assert_eq!(cd, Some(63));
    let (d, _) = VerifiedEngine::run_verified(|| diameter(&path));
    assert_eq!(d, 63);
}

mod adjgraph_csr;
