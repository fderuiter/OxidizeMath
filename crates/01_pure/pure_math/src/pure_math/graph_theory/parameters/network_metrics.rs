use crate::pure_math::graph_theory::graph::Graph;
use petgraph::algo::dijkstra;
use petgraph::graph::NodeIndex;
use std::collections::HashMap;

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
/// Uses unweighted shortest-path distances ($w = 1$) and scales disconnected components of size
/// $r + 1$ by $\frac{r}{|V|-1} \cdot \frac{r}{\sum_{v \neq u} d(u, v)} \in [0, 1]$.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn closeness_centrality<N, E>(g: &Graph<N, E>) -> HashMap<NodeIndex, f64> {
    let mut centrality = HashMap::new();
    let node_count = g.graph.node_count();

    if node_count <= 1 {
        for node in g.graph.node_indices() {
            centrality.insert(node, 0.0);
        }
        return centrality;
    }

    let total_others = (node_count - 1) as f64;
    for node in g.graph.node_indices() {
        let dists = dijkstra(&g.graph, node, None, |_| 1usize);
        let reachable_others = dists.len().saturating_sub(1);
        let sum_dist: usize = dists
            .iter()
            .filter_map(|(&v, &d)| (v != node).then_some(d))
            .sum();

        let c = if reachable_others > 0 && sum_dist > 0 {
            let r = reachable_others as f64;
            ((r / total_others) * (r / (sum_dist as f64))).clamp(0.0, 1.0)
        } else {
            0.0
        };
        centrality.insert(node, c);
    }

    centrality
}

/// Computes the exact unweighted geodesic diameter when `g` is connected, or `None` if disconnected.
///
/// Evaluates the maximum all-pairs shortest-path eccentricity
/// $$\mathrm{diam}(G) = \max_{u, v \in V} d_G(u, v)$$
/// per Newman (2010), *Networks: An Introduction*, Oxford University Press
/// (`DOI: 10.1093/acprof:oso/9780199206650.001.0001`).
///
/// # Stability
/// Executes exact unit-weight breadth-first shortest-path sweeps from each vertex in $O(|V|(|V| + |E|))$
/// integer arithmetic without floating-point accumulation error.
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
    let mut max_dist = 0usize;
    for node in g.graph.node_indices() {
        let dists = dijkstra(&g.graph, node, None, |_| 1usize);
        if dists.len() < node_count {
            return None;
        }
        for &d in dists.values() {
            if d > max_dist {
                max_dist = d;
            }
        }
    }
    Some(max_dist)
}

/// Calculates the maximum finite geodesic distance across reachable pairs in `g`.
///
/// Prefer [`checked_diameter`] to distinguish disconnected graphs (`None`) from connected diameters.
#[verified_engine::verified]
pub fn diameter<N, E>(g: &Graph<N, E>) -> usize {
    let mut max_dist = 0;
    for node in g.graph.node_indices() {
        let dists = dijkstra(&g.graph, node, None, |_| 1);
        for &d in dists.values() {
            if d > max_dist {
                max_dist = d;
            }
        }
    }
    max_dist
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
