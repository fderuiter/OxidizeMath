//! Augmenting-path and minimum-cut trace reconstruction helpers for [`super::max_flow_min_cut`].

use super::EdmondsKarpScratch;

#[verified_engine::verified(alloc_ok = "output_container")]
pub(super) fn reconstruct_augmenting_path(
    scratch: &EdmondsKarpScratch,
    source: usize,
    sink: usize,
) -> (Vec<usize>, Vec<usize>) {
    let mut rev_nodes = Vec::new();
    let mut rev_edges = Vec::new();
    let mut cur = sink;
    rev_nodes.push(sink);
    let mut guard = 0usize;
    let parent_arc = scratch.parent_arc_slice();
    while cur != source && guard < scratch.num_nodes {
        let arc = parent_arc[cur];
        rev_edges.push(arc / 2);
        let (u, _) = scratch.arc_endpoints(arc);
        rev_nodes.push(u);
        cur = u;
        guard += 1;
    }
    rev_nodes.reverse();
    rev_edges.reverse();
    assert_eq!(rev_nodes.len(), rev_edges.len() + 1);
    (rev_nodes, rev_edges)
}

#[verified_engine::verified(alloc_ok = "output_container")]
pub(super) fn collect_cut_edges(scratch: &EdmondsKarpScratch, source_side: &[bool]) -> Vec<usize> {
    let edge_u = scratch.edge_u_slice();
    let edge_v = scratch.edge_v_slice();
    let mut cut_edges = Vec::new();
    let mut e = 0usize;
    while e < scratch.num_edges {
        let u = edge_u[e];
        let v = edge_v[e];
        let crosses = if scratch.directed {
            source_side[u] && !source_side[v]
        } else {
            source_side[u] != source_side[v]
        };
        if crosses {
            cut_edges.push(e);
        }
        e += 1;
    }
    assert!(cut_edges.len() <= scratch.num_edges);
    cut_edges
}

// [cite:graph_parameters_rust]
