// [cite:pure_combinatorics]
use crate::pure_math::graph_theory::graph::{CsrGraph, Graph};
use petgraph::graph::NodeIndex;
pub use pure_combinatorics::metrics::{
    average_clustering_csr, bfs_distances_into, closeness_centrality_into,
    clustering_coefficients_into, degree_centrality_into, diameter_csr,
};
use std::collections::HashMap;

/// Calculates the degree centrality for each node in the graph via [`CsrGraph`].
#[verified_engine::verified]
pub fn degree_centrality<N, E>(g: &Graph<N, E>) -> HashMap<NodeIndex, f64> {
    let n = g.graph.node_count();
    let mut centrality = HashMap::with_capacity(n);
    if let Ok((row_ptr, col_ind)) = g.to_csr_buffers()
        && let Ok(csr) = CsrGraph::new(n, &row_ptr, &col_ind)
    {
        let mut out = vec![0.0; n];
        if degree_centrality_into(&csr, &mut out).is_ok() {
            for (idx, &val) in out.iter().enumerate() {
                centrality.insert(NodeIndex::new(idx), val);
            }
            return centrality;
        }
    }
    for node in g.graph.node_indices() {
        centrality.insert(node, 0.0);
    }
    centrality
}

/// Calculates the closeness centrality for each node in the graph via `#![no_std]` BFS on [`CsrGraph`].
#[verified_engine::verified]
pub fn closeness_centrality<N, E>(g: &Graph<N, E>) -> HashMap<NodeIndex, f64> {
    let n = g.graph.node_count();
    let mut centrality = HashMap::with_capacity(n);
    if n <= 1 {
        for node in g.graph.node_indices() {
            centrality.insert(node, 0.0);
        }
        return centrality;
    }
    if let Ok((row_ptr, col_ind)) = g.to_csr_buffers()
        && let Ok(csr) = CsrGraph::new(n, &row_ptr, &col_ind)
    {
        let numerator = (n - 1) as f64;
        let mut dists = vec![usize::MAX; n];
        let mut queue = vec![0usize; n];
        for u in 0..n {
            let _ = bfs_distances_into(&csr, u, &mut dists, &mut queue);
            let sum_dist: usize = dists.iter().copied().filter(|&d| d != usize::MAX).sum();
            let c = if sum_dist > 0 {
                numerator / (sum_dist as f64)
            } else {
                0.0
            };
            centrality.insert(NodeIndex::new(u), c);
        }
    }
    centrality
}

/// Calculates the global diameter of the graph via `#![no_std]` BFS on [`CsrGraph`].
#[verified_engine::verified]
pub fn diameter<N, E>(g: &Graph<N, E>) -> usize {
    let n = g.graph.node_count();
    if n <= 1 {
        return 0;
    }
    let Ok((row_ptr, col_ind)) = g.to_csr_buffers() else {
        return 0;
    };
    let Ok(csr) = CsrGraph::new(n, &row_ptr, &col_ind) else {
        return 0;
    };
    let mut dists = vec![usize::MAX; n];
    let mut queue = vec![0usize; n];
    if let Ok(Some(d)) = diameter_csr(&csr, &mut dists, &mut queue) {
        return d;
    }
    let mut max_dist = 0usize;
    for u in 0..n {
        let _ = bfs_distances_into(&csr, u, &mut dists, &mut queue);
        for &d in &dists {
            if d != usize::MAX && d > max_dist {
                max_dist = d;
            }
        }
    }
    max_dist
}

/// Calculates the local clustering coefficient for each node via [`clustering_coefficients_into`].
#[verified_engine::verified]
pub fn clustering_coefficients<N, E>(g: &Graph<N, E>) -> HashMap<NodeIndex, f64> {
    let n = g.graph.node_count();
    let mut clustering = HashMap::with_capacity(n);
    if let Ok((row_ptr, col_ind)) = g.to_csr_buffers()
        && let Ok(csr) = CsrGraph::new(n, &row_ptr, &col_ind)
    {
        let mut out = vec![0.0; n];
        if clustering_coefficients_into(&csr, &mut out).is_ok() {
            for (idx, &val) in out.iter().enumerate() {
                clustering.insert(NodeIndex::new(idx), val);
            }
        }
    }
    clustering
}

/// Calculates the average clustering coefficient of the graph via [`average_clustering_csr`].
#[verified_engine::verified]
pub fn average_clustering_coefficient<N, E>(g: &Graph<N, E>) -> f64 {
    let n = g.graph.node_count();
    if n == 0 {
        return 0.0;
    }
    let mut scratch = vec![0.0; n];
    if let Ok((row_ptr, col_ind)) = g.to_csr_buffers()
        && let Ok(csr) = CsrGraph::new(n, &row_ptr, &col_ind)
        && let Ok(avg) = average_clustering_csr(&csr, &mut scratch)
    {
        return avg;
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use verified_engine::engine::VerifiedEngine;

    #[test]
    #[verified_engine::verified]
    fn csr_and_graph_wrapper_metrics_agree_and_run_zero_alloc() {
        let mut g = Graph::new();
        let a = g.add_node("a");
        let b = g.add_node("b");
        let c = g.add_node("c");
        let d = g.add_node("d");
        g.add_edge(a, b, 1);
        g.add_edge(b, c, 1);
        g.add_edge(a, c, 1);
        g.add_edge(c, d, 1);

        assert_eq!(diameter(&g), 2);
        let deg = degree_centrality(&g);
        assert!((deg[&c] - 1.0).abs() < 1e-12);
        let clust = clustering_coefficients(&g);
        assert!((clust[&a] - 1.0).abs() < 1e-12);
        assert!((average_clustering_coefficient(&g) - (1.0 + 1.0 + 1.0 / 3.0) / 4.0).abs() < 1e-12);

        let (rp, ci) = g.to_csr_buffers().unwrap();
        let csr = CsrGraph::new(4, &rp, &ci).unwrap();
        let mut d_buf = [0usize; 4];
        let mut q_buf = [0usize; 4];
        let mut c_buf = [0.0f64; 4];
        let (diam, _) = VerifiedEngine::run_verified(|| {
            clustering_coefficients_into(&csr, &mut c_buf).unwrap();
            diameter_csr(&csr, &mut d_buf, &mut q_buf).unwrap()
        });
        assert_eq!(diam, Some(2));
        assert!((c_buf[0] - 1.0).abs() < 1e-12);
    }
}
