//! Regression tests for `AdjGraph::add_edge` bounds and lazy CSR caching.

use pure_math::pure_math::graph_theory::{
    dijkstra::try_dijkstra,
    graph::{DiGraph, EdgeIndex, Graph, NodeIndex, UnGraph},
    parameters::{
        modulator::vertex_cover,
        network_metrics::{checked_diameter, diameter},
    },
};
use verified_engine::engine::VerifiedEngine;

#[test]
#[verified_engine::verified]
fn test_adjgraph_add_edge_out_of_bounds_consistency() {
    let mut dg: DiGraph<(), f64> = DiGraph::new();
    let a = dg.add_node(());
    let b = dg.add_node(());
    assert_eq!(dg.add_edge(a, b, 2.5), EdgeIndex::new(0));
    let oob_v = NodeIndex::new(5);
    assert_eq!(dg.add_edge(a, oob_v, -1.0), EdgeIndex::new(1));
    assert_eq!(
        dg.add_edge(NodeIndex::new(9), b, f64::NAN),
        EdgeIndex::new(1)
    );

    for check_after_grow in [false, true] {
        if check_after_grow {
            for _ in 0..5 {
                dg.add_node(());
            }
        }
        assert_eq!(dg.edge_count(), 1);
        assert_eq!(dg.edge_references().count(), 1);
        assert!(!dg.contains_edge(a, oob_v));
        assert_eq!(dg.neighbors(a).collect::<Vec<_>>(), vec![b]);
        let view = dg.csr_structure_view();
        assert_eq!(view.row_cols(a.index()), &[b.index()]);
        assert!(view.row_cols(b.index()).is_empty());
        let res = try_dijkstra(&dg, a).expect("ghost edge must not break try_dijkstra");
        assert!((res.distances[&b] - 2.5).abs() < 1e-12);
    }

    let mut ug: Graph<(), ()> = Graph::new();
    let u0 = ug.add_node(());
    let u1 = ug.add_node(());
    ug.add_edge(u0, u1, ());
    ug.add_edge(u0, NodeIndex::new(4), ());
    for grow in [false, true] {
        if grow {
            for _ in 0..4 {
                ug.add_node(());
            }
        }
        assert_eq!(ug.graph.edge_count(), 1);
        let cover = vertex_cover(&ug);
        assert!(cover.iter().all(|n| n.index() < 2));
        assert!(cover.contains(&u0) || cover.contains(&u1));
    }
}

#[test]
#[verified_engine::verified]
fn test_adjgraph_lazy_csr_invalidation_self_loop_traits_and_zero_alloc() {
    fn assert_adj_traits<T: Clone + Send + Sync + std::fmt::Debug>() {}
    fn assert_send_sync<T: Send + Sync>() {}
    assert_adj_traits::<DiGraph<(), f64>>();
    assert_adj_traits::<UnGraph<(), ()>>();
    assert_send_sync::<Graph<(), ()>>();

    let empty: UnGraph<(), ()> = UnGraph::new_undirected();
    let empty_view = empty.csr_structure_view();
    assert_eq!(empty_view.nrows(), 0);
    assert_eq!(empty_view.row_ptr(), &[0]);
    assert!(empty_view.col_ind().is_empty());

    let mut g: UnGraph<(), ()> = UnGraph::new_undirected();
    let n0 = g.add_node(());
    let n1 = g.add_node(());
    g.add_edge(n0, n1, ());
    g.add_edge(n0, n0, ()); // undirected self-loop: 1 col_ind entry, not 2
    let cloned_unread = g.clone();
    let v1 = g.csr_structure_view();
    assert_eq!(v1.row_cols(0), &[1, 0]);
    assert_eq!(v1.row_cols(1), &[0]);
    assert_eq!(v1.col_ind().len(), 3);
    assert_eq!(cloned_unread.csr_structure_view().col_ind(), &[1, 0, 0]);

    let cloned_ready = g.clone();
    let n2 = g.add_node(());
    g.add_edge(n1, n2, ());
    let v2 = g.csr_structure_view();
    assert_eq!(v2.nrows(), 3);
    assert_eq!(v2.row_cols(1), &[0, 2]);
    assert_eq!(v2.row_cols(2), &[1]);
    assert_eq!(cloned_ready.csr_structure_view().nrows(), 2);

    let mut path: Graph<(), ()> = Graph::new();
    let ns: Vec<NodeIndex> = (0..16).map(|_| path.add_node(())).collect();
    for i in 0..15 {
        path.add_edge(ns[i], ns[i + 1], ());
    }
    let (cd1, _) = VerifiedEngine::run_verified(|| checked_diameter(&path));
    assert_eq!(cd1, Some(15));
    let n16 = path.add_node(());
    path.add_edge(ns[15], n16, ());
    let (cd2, _) = VerifiedEngine::run_verified(|| checked_diameter(&path));
    let (d2, _) = VerifiedEngine::run_verified(|| diameter(&path));
    assert_eq!((cd2, d2), (Some(16), 16));
}

fn build_path_ungraph(n: usize) -> UnGraph<(), ()> {
    let mut g = UnGraph::new_undirected();
    let ns: Vec<NodeIndex> = (0..n).map(|_| g.add_node(())).collect();
    for i in 0..n.saturating_sub(1) {
        g.add_edge(ns[i], ns[i + 1], ());
    }
    g
}

#[test]
#[verified_engine::verified]
fn test_adjgraph_lazy_csr_zero_alloc_after_construction_mutation_and_clone() {
    let empty: Graph<(), ()> = Graph::new();
    let (empty_rows, empty_m) = VerifiedEngine::run_verified(|| empty.csr_structure_view().nrows());
    assert_eq!((empty_rows, empty_m.heap_allocations), (0, 0));

    let mut path = Graph {
        graph: build_path_ungraph(12),
    };
    let unread_clone = Graph {
        graph: path.graph.clone(),
    };

    let (cd_orig, m_orig) = VerifiedEngine::run_verified(|| checked_diameter(&path));
    assert_eq!((cd_orig, m_orig.heap_allocations), (Some(11), 0));

    let (cd_unread, m_unread) = VerifiedEngine::run_verified(|| checked_diameter(&unread_clone));
    assert_eq!((cd_unread, m_unread.heap_allocations), (Some(11), 0));

    let mut ready_clone = Graph {
        graph: path.graph.clone(),
    };
    let (cd_ready, m_ready) = VerifiedEngine::run_verified(|| checked_diameter(&ready_clone));
    assert_eq!((cd_ready, m_ready.heap_allocations), (Some(11), 0));

    let n12_a = path.add_node(());
    path.add_edge(NodeIndex::new(11), n12_a, ());
    let (cd_mut, m_mut) = VerifiedEngine::run_verified(|| checked_diameter(&path));
    assert_eq!((cd_mut, m_mut.heap_allocations), (Some(12), 0));

    let n12_b = ready_clone.add_node(());
    ready_clone.add_edge(NodeIndex::new(11), n12_b, ());
    let (cd_clone_mut, m_clone_mut) =
        VerifiedEngine::run_verified(|| checked_diameter(&ready_clone));
    assert_eq!((cd_clone_mut, m_clone_mut.heap_allocations), (Some(12), 0));
}
