use crate::pure_math::graph_theory::graph::Graph;
use petgraph::graph::NodeIndex;
use petgraph::visit::EdgeRef;
use std::collections::HashMap;

/// Computes the induced-subgraph degeneracy $k(G) = \max_{H \subseteq G} \delta(H)$ of simple underlying graph `g`.
///
/// Strips self-loops ($u = v$) and deduplicates parallel multiedges prior to Matula-Beck
/// smallest-last vertex peeling so $k(G) \le \mathrm{tw}(G)$ holds across all multigraph inputs.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn degeneracy<N, E>(g: &Graph<N, E>) -> usize
where
    N: Clone,
    E: Clone,
{
    let nodes: Vec<NodeIndex> = g.graph.node_indices().collect();
    let n = nodes.len();
    if n <= 1 {
        return 0;
    }

    let mut idx_map = HashMap::with_capacity(n);
    for (dense, &ni) in nodes.iter().enumerate() {
        idx_map.insert(ni, dense);
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for edge in g.graph.edge_references() {
        let Some(&u) = idx_map.get(&edge.source()) else {
            continue;
        };
        let Some(&v) = idx_map.get(&edge.target()) else {
            continue;
        };
        if u != v {
            adj[u].push(v);
            adj[v].push(u);
        }
    }
    let mut deg = vec![0usize; n];
    for (u, nbrs) in adj.iter_mut().enumerate() {
        nbrs.sort_unstable();
        nbrs.dedup();
        deg[u] = nbrs.len();
    }

    let mut removed = vec![false; n];
    let mut max_core = 0usize;
    for _ in 0..n {
        let Some(best_u) = (0..n).filter(|&u| !removed[u]).min_by_key(|&u| deg[u]) else {
            break;
        };
        if deg[best_u] > max_core {
            max_core = deg[best_u];
        }
        removed[best_u] = true;
        for &v in &adj[best_u] {
            if !removed[v] {
                deg[v] = deg[v].saturating_sub(1);
            }
        }
    }
    max_core
}

// [cite:graph_parameters_rust]
