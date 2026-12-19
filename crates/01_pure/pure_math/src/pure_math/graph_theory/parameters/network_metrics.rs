use crate::pure_math::graph_theory::graph::{Graph, NodeIndex};
use engine_graph::{
    closeness_centrality_into, closeness_diameter_workspace_bytes, graph_diameter_into,
};
use math_memory::{AlignedBytes, ByteArena, OwnedByteArena};
use std::collections::HashMap;

const STACK_METRIC_ARENA_BYTES: usize = 4096;

#[verified_engine::verified(alloc_ok = "output_container")]
fn unique_simple_neighbors<N, E>(g: &Graph<N, E>, node: NodeIndex) -> Vec<NodeIndex> {
    let mut neighbors: Vec<NodeIndex> = g.graph.neighbors(node).filter(|&v| v != node).collect();
    neighbors.sort_unstable_by_key(|v| v.index());
    neighbors.dedup();
    neighbors
}

/// Calculates the normalized simple degree centrality $C_D(u) = \frac{|N(u)|}{|V|-1} \in [0, 1]$ for each node.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn degree_centrality<N, E>(g: &Graph<N, E>) -> HashMap<NodeIndex, f64> {
    let mut centrality = HashMap::new();
    let node_count = g.graph.node_count();

    if node_count <= 1 {
        for node in g.graph.node_indices() {
            centrality.insert(node, 0.0);
        }
        return centrality;
    }

    let denominator = (node_count - 1) as f64;
    for node in g.graph.node_indices() {
        let degree = unique_simple_neighbors(g, node).len() as f64;
        centrality.insert(node, (degree / denominator).clamp(0.0, 1.0));
    }

    centrality
}

/// Calculates Wasserman-Faust component-normalized closeness centrality for each node.
///
/// Uses unweighted shortest-path distances ($w = 1$) via `engine_graph::closeness_centrality_into`
/// and scales disconnected components of size $r + 1$ by $\frac{r}{|V|-1} \cdot \frac{r}{\sum_{v \neq u} d(u, v)} \in [0, 1]$.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn closeness_centrality<N, E>(g: &Graph<N, E>) -> HashMap<NodeIndex, f64> {
    let node_count = g.graph.node_count();
    let mut centrality = HashMap::with_capacity(node_count);
    if node_count <= 1 {
        for node in g.graph.node_indices() {
            centrality.insert(node, 0.0);
        }
        return centrality;
    }

    let view = g.csr_structure_view();
    let mut out = vec![0.0_f64; node_count];
    let needed = closeness_diameter_workspace_bytes(node_count);
    let mut arena = OwnedByteArena::with_capacity(needed.max(64));
    let _ = closeness_centrality_into(view, &mut out, &mut arena);
    for (idx, val) in out.into_iter().enumerate() {
        centrality.insert(NodeIndex::new(idx), val);
    }
    centrality
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn checked_diameter_heap<N, E>(g: &Graph<N, E>, needed: usize) -> Option<usize> {
    let mut arena = OwnedByteArena::with_capacity(needed.max(64));
    graph_diameter_into(g.csr_structure_view(), &mut arena)
        .ok()
        .flatten()
}

/// Computes the exact unweighted geodesic diameter when `g` is connected, or `None` if disconnected.
///
/// Evaluates the maximum all-pairs shortest-path eccentricity
/// $$\mathrm{diam}(G) = \max_{u, v \in V} d_G(u, v)$$
/// per Newman (2010), *Networks: An Introduction*, Oxford University Press
/// (`DOI: 10.1093/acprof:oso/9780199206650.001.0001`).
///
/// # Stability
/// Executes exact unit-weight breadth-first shortest-path sweeps via `engine_graph::graph_diameter_into`
/// with zero heap allocations on stack-sized graphs (`|V| <= 64`).
///
/// # Domain of Validity
/// Returns `Some(0)` on empty or 1-vertex graphs, `Some(max_dist)` on finite connected graphs, and
/// `None` whenever `g` has two or more connected components ($d_G(u, v) = \infty$).
///
/// # Examples
/// ```rust
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::pure_math::graph_theory::{
///     graph::Graph,
///     parameters::network_metrics::checked_diameter,
/// };
///
/// let mut disconnected = Graph::<(), ()>::new();
/// disconnected.add_node(());
/// disconnected.add_node(());
/// assert_eq!(checked_diameter(&disconnected), None);
/// ```
#[must_use]
#[verified_engine::verified]
pub fn checked_diameter<N, E>(g: &Graph<N, E>) -> Option<usize> {
    let node_count = g.graph.node_count();
    if node_count <= 1 {
        return Some(0);
    }
    let needed = closeness_diameter_workspace_bytes(node_count);
    if needed <= STACK_METRIC_ARENA_BYTES {
        let mut buf = AlignedBytes::<STACK_METRIC_ARENA_BYTES>::zeroed();
        let mut arena = ByteArena::new(buf.as_mut_slice());
        graph_diameter_into(g.csr_structure_view(), &mut arena)
            .ok()
            .flatten()
    } else {
        checked_diameter_heap(g, needed)
    }
}

#[verified_engine::verified]
fn max_finite_bfs_distance<W: math_memory::SolverWorkspace>(
    view: engine_graph::CsrStructureView<'_>,
    arena: &mut W,
) -> usize {
    let n = view.nrows();
    let mut sub = arena.reborrow();
    let mut cur = sub.cursor();
    let (Ok(dist), Ok(queue)) = (cur.alloc_slice::<usize>(n), cur.alloc_slice::<usize>(n)) else {
        return 0;
    };
    let mut max_dist = 0usize;
    for s in 0..n {
        dist.fill(engine_graph::NO_VERTEX);
        dist[s] = 0;
        queue[0] = s;
        let (mut qh, mut qt) = (0usize, 1usize);
        while qh < qt {
            let u = queue[qh];
            qh += 1;
            let du = dist[u];
            if du > max_dist {
                max_dist = du;
            }
            for &v in view.row_cols(u) {
                if dist[v] == engine_graph::NO_VERTEX {
                    dist[v] = du + 1;
                    queue[qt] = v;
                    qt += 1;
                }
            }
        }
    }
    max_dist
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
fn diameter_heap<N, E>(g: &Graph<N, E>, needed: usize) -> usize {
    let mut arena = OwnedByteArena::with_capacity(needed.max(64));
    max_finite_bfs_distance(g.csr_structure_view(), &mut arena)
}

/// Calculates the maximum finite geodesic distance across reachable pairs in `g`.
///
/// Prefer [`checked_diameter`] to distinguish disconnected graphs (`None`) from connected diameters.
#[verified_engine::verified]
pub fn diameter<N, E>(g: &Graph<N, E>) -> usize {
    if let Some(d) = checked_diameter(g) {
        return d;
    }
    let n = g.graph.node_count();
    let needed = closeness_diameter_workspace_bytes(n);
    if needed <= STACK_METRIC_ARENA_BYTES {
        let mut buf = AlignedBytes::<STACK_METRIC_ARENA_BYTES>::zeroed();
        let mut arena = ByteArena::new(buf.as_mut_slice());
        max_finite_bfs_distance(g.csr_structure_view(), &mut arena)
    } else {
        diameter_heap(g, needed)
    }
}

/// Calculates the local Watts-Strogatz simple clustering coefficient $C_u \in [0, 1]$ for each node.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn clustering_coefficients<N, E>(g: &Graph<N, E>) -> HashMap<NodeIndex, f64> {
    let mut clustering = HashMap::new();

    for node in g.graph.node_indices() {
        let neighbors = unique_simple_neighbors(g, node);
        let k = neighbors.len();

        if k < 2 {
            clustering.insert(node, 0.0);
            continue;
        }

        let mut links = 0usize;
        for i in 0..k {
            for j in (i + 1)..k {
                if g.graph.contains_edge(neighbors[i], neighbors[j]) {
                    links += 1;
                }
            }
        }

        let possible_links = (k * (k - 1)) / 2;
        let c = ((links as f64) / (possible_links as f64)).clamp(0.0, 1.0);
        clustering.insert(node, c);
    }

    clustering
}

/// Calculates the average clustering coefficient of the graph.
#[verified_engine::verified]
pub fn average_clustering_coefficient<N, E>(g: &Graph<N, E>) -> f64 {
    let coeffs = clustering_coefficients(g);
    if coeffs.is_empty() {
        return 0.0;
    }
    let sum: f64 = coeffs.values().sum();
    sum / (coeffs.len() as f64)
}

// [cite:graph_parameters_rust]
