// [cite:dijkstra]
use super::error::GraphTheoryError;
use petgraph::graph::NodeIndex;
use petgraph::visit::{
    Data, EdgeRef, IntoEdgeReferences, IntoEdges, IntoNodeIdentifiers, Visitable,
};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::hash::Hash;
use std::ops::Add;

/// Result of Dijkstra's or Bellman-Ford's single-source shortest-path algorithm.
/// Contains the shortest distance to each reachable node and the predecessor map.
pub struct DijkstraResult<W> {
    /// An upper bound on the weight of the shortest path from source s to vertex v.
    /// In the end, this is the true shortest distance.
    pub distances: HashMap<NodeIndex, W>,
    /// The vertex that immediately precedes v on the shortest path currently known.
    pub predecessors: HashMap<NodeIndex, NodeIndex>,
}

/// Structure to represent the state in the Priority Queue.
/// It holds the current estimated cost to reach a node.
#[derive(Copy, Clone)]
struct State<W> {
    cost: W,
    node: NodeIndex,
}

#[verified_engine::verified]
fn is_ordered_scalar<W: PartialOrd>(val: &W) -> bool {
    val.partial_cmp(val).is_some()
}

impl<W: PartialOrd> PartialEq for State<W> {
    #[verified_engine::verified]
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<W: PartialOrd> Eq for State<W> {}

/// Implements `Ord` for `State` to form a min-heap over `BinaryHeap`.
impl<W: PartialOrd> Ord for State<W> {
    #[verified_engine::verified]
    fn cmp(&self, other: &Self) -> Ordering {
        match other.cost.partial_cmp(&self.cost) {
            Some(ord) => ord.then_with(|| self.node.index().cmp(&other.node.index())),
            None => match (
                is_ordered_scalar(&self.cost),
                is_ordered_scalar(&other.cost),
            ) {
                (true, false) => Ordering::Greater,
                (false, true) => Ordering::Less,
                _ => self.node.index().cmp(&other.node.index()),
            },
        }
    }
}

impl<W: PartialOrd> PartialOrd for State<W> {
    #[verified_engine::verified]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Dijkstra's Algorithm
///
/// Finds the shortest path distance from a source vertex `s` to every other vertex `v`.
///
/// # Arguments
///
/// * `graph` - The graph to search. Must implement `IntoEdges` and `Visitable`.
/// * `start` - The source node `s`.
///
/// # Returns
///
/// A `DijkstraResult` containing the distances and predecessors.
///
/// # Examples
///
/// ```rust
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::pure_math::graph_theory::dijkstra::dijkstra;
/// use math_explorer::petgraph::graph::Graph;
///
/// let mut graph = Graph::<(), f64>::new();
/// let n0 = graph.add_node(());
/// let n1 = graph.add_node(());
/// let n2 = graph.add_node(());
/// let n3 = graph.add_node(());
///
/// graph.add_edge(n0, n1, 1.0);
/// graph.add_edge(n0, n2, 4.0);
/// graph.add_edge(n1, n2, 2.0);
/// graph.add_edge(n1, n3, 6.0);
/// graph.add_edge(n2, n3, 3.0);
///
/// let result = dijkstra(&graph, n0);
///
/// // Shortest path from n0 to n2 is n0 -> n1 -> n2 (1.0 + 2.0 = 3.0)
/// assert_eq!(result.distances[&n2], 3.0);
/// ```
///
/// # Mathematics
///
/// Solves the single-source shortest path problem for a graph with non-negative edge weights.
///
/// ## Relaxation Principle
/// If `d[v] > d[u] + w(u, v)`, then we update `d[v] = d[u] + w(u, v)`.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn dijkstra<G, W>(graph: G, start: NodeIndex) -> DijkstraResult<W>
where
    G: IntoEdges + Visitable<NodeId = NodeIndex> + Data<EdgeWeight = W>,
    G::NodeId: Eq + Hash,
    W: Copy + Default + Add<Output = W> + PartialOrd,
{
    let mut distances: HashMap<NodeIndex, W> = HashMap::new();
    let mut predecessors: HashMap<NodeIndex, NodeIndex> = HashMap::new();
    let mut settled: HashSet<NodeIndex> = HashSet::new();
    let mut priority_queue = BinaryHeap::new();

    let zero = W::default();
    distances.insert(start, zero);
    priority_queue.push(State {
        cost: zero,
        node: start,
    });

    while let Some(State { cost: d_u, node: u }) = priority_queue.pop() {
        if !settled.insert(u) {
            continue;
        }

        for edge in graph.edges(u) {
            let v = edge.target();
            if settled.contains(&v) {
                continue;
            }
            let w_uv = *edge.weight();
            let new_dist = d_u + w_uv;
            if new_dist.partial_cmp(&d_u).is_none() {
                continue;
            }

            let is_shorter = match distances.get(&v) {
                Some(&d_v) => new_dist < d_v,
                None => true,
            };

            if is_shorter {
                distances.insert(v, new_dist);
                predecessors.insert(v, u);
                priority_queue.push(State {
                    cost: new_dist,
                    node: v,
                });
            }
        }
    }

    DijkstraResult {
        distances,
        predecessors,
    }
}

/// Fallible single-source shortest-path solver enforcing finite non-negative edge weights.
///
/// Computes geodesic distances satisfying Bellman's optimality equation
/// $$d(v) = \min_{e=(u,v) \in E} \bigl(d(u) + w(e)\bigr), \quad d(s) = 0, \quad w(e) \ge 0$$
/// per Dijkstra (1959), *Numerische Mathematik* 1, 269-271 (`DOI: 10.1007/BF01386390`).
///
/// # Stability
/// Validates finite $w(e) \ge 0$ prior to heap relaxation and tracks settled vertices explicitly
/// so each vertex is expanded at most once in $O((|V| + |E|) \log |V|)$ time.
///
/// # Domain of Validity
/// Requires every edge weight in `graph` to be finite and non-negative (`w.is_finite() && w >= 0.0`);
/// returns [`GraphTheoryError::InvalidWeight`] on negative, `NaN`, or infinite weights.
///
/// # Examples
/// ```rust
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::petgraph::graph::DiGraph;
/// use math_explorer::pure_math::graph_theory::dijkstra::try_dijkstra;
///
/// let mut g = DiGraph::<(), f64>::new();
/// let a = g.add_node(());
/// let b = g.add_node(());
/// g.add_edge(a, b, 2.5);
/// let res = try_dijkstra(&g, a)?;
/// assert!((res.distances[&b] - 2.5).abs() < 1e-12);
/// # Ok::<(), math_explorer::error::Error>(())
/// ```
#[verified_engine::verified]
pub fn try_dijkstra<G>(graph: G, start: NodeIndex) -> Result<DijkstraResult<f64>, GraphTheoryError>
where
    G: IntoEdges + IntoEdgeReferences + Visitable<NodeId = NodeIndex> + Data<EdgeWeight = f64>,
    G::NodeId: Eq + Hash,
{
    for edge in graph.edge_references() {
        let w = *edge.weight();
        if !w.is_finite() || w < 0.0 {
            return Err(GraphTheoryError::InvalidWeight { value: w });
        }
    }
    Ok(dijkstra(graph, start))
}

/// Bellman-Ford single-source shortest-path solver for signed directed graphs.
///
/// Iteratively relaxes directed edges across $|V| - 1$ dynamic-programming stages
/// $$d^{(k)}(v) = \min\!\Bigl(d^{(k-1)}(v),\; \min_{(u,v) \in E} \bigl(d^{(k-1)}(u) + w(u, v)\bigr)\Bigr)$$
/// per Bellman (1958), *Quarterly of Applied Mathematics* 16(1), 87-90 (`DOI: 10.1090/qam/102435`).
///
/// # Stability
/// Terminates in at most $|V| - 1$ sweeps ($O(|V||E|)$ deterministic polynomial time) with early
/// exit once a fixed point is reached, and checks a $|V|$-th sweep to reject reachable negative cycles.
///
/// # Domain of Validity
/// Accepts finite real edge weights $w(u, v) \in (-\infty, +\infty)$ on directed graphs without
/// reachable negative-weight cycles; returns [`GraphTheoryError::InvalidWeight`] on non-finite
/// weights and [`GraphTheoryError::NegativeCycle`] when a reachable negative cycle exists.
///
/// # Examples
/// ```rust
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::petgraph::graph::DiGraph;
/// use math_explorer::pure_math::graph_theory::dijkstra::bellman_ford;
///
/// let mut dag = DiGraph::<(), f64>::new();
/// let s = dag.add_node(());
/// let u = dag.add_node(());
/// let t = dag.add_node(());
/// dag.add_edge(s, u, 4.0);
/// dag.add_edge(u, t, -2.5);
/// dag.add_edge(s, t, 3.0);
/// let res = bellman_ford(&dag, s)?;
/// assert!((res.distances[&t] - 1.5).abs() < 1e-12);
/// # Ok::<(), math_explorer::error::Error>(())
/// ```
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn bellman_ford<G>(graph: G, start: NodeIndex) -> Result<DijkstraResult<f64>, GraphTheoryError>
where
    G: IntoNodeIdentifiers
        + IntoEdgeReferences
        + Visitable<NodeId = NodeIndex>
        + Data<EdgeWeight = f64>,
    G::NodeId: Eq + Hash,
{
    let mut node_count = 0usize;
    let mut has_start = false;
    for nid in graph.node_identifiers() {
        node_count += 1;
        if nid == start {
            has_start = true;
        }
    }
    let mut edges: Vec<(NodeIndex, NodeIndex, f64)> = Vec::new();
    for edge in graph.edge_references() {
        let w = *edge.weight();
        if !w.is_finite() {
            return Err(GraphTheoryError::InvalidWeight { value: w });
        }
        edges.push((edge.source(), edge.target(), w));
    }

    let mut distances: HashMap<NodeIndex, f64> = HashMap::new();
    let mut predecessors: HashMap<NodeIndex, NodeIndex> = HashMap::new();
    if !has_start {
        return Ok(DijkstraResult {
            distances,
            predecessors,
        });
    }
    distances.insert(start, 0.0);

    for _ in 0..node_count.saturating_sub(1) {
        if !relax_bellman_ford_round(&edges, &mut distances, &mut predecessors)? {
            break;
        }
    }
    for &(u, v, w) in &edges {
        if let Some(&d_u) = distances.get(&u) {
            let cand = d_u + w;
            if !cand.is_finite() {
                return Err(GraphTheoryError::InvalidWeight { value: cand });
            }
            if let Some(&d_v) = distances.get(&v)
                && cand < d_v - 1e-15 * d_v.abs().max(1.0)
            {
                return Err(GraphTheoryError::NegativeCycle);
            }
        }
    }
    Ok(DijkstraResult {
        distances,
        predecessors,
    })
}

#[verified_engine::verified]
fn relax_bellman_ford_round(
    edges: &[(NodeIndex, NodeIndex, f64)],
    distances: &mut HashMap<NodeIndex, f64>,
    predecessors: &mut HashMap<NodeIndex, NodeIndex>,
) -> Result<bool, GraphTheoryError> {
    let mut updated = false;
    for &(u, v, w) in edges {
        let Some(&d_u) = distances.get(&u) else {
            continue;
        };
        let cand = d_u + w;
        if !cand.is_finite() {
            return Err(GraphTheoryError::InvalidWeight { value: cand });
        }
        if distances.get(&v).is_none_or(|&d_v| cand < d_v) {
            distances.insert(v, cand);
            predecessors.insert(v, u);
            updated = true;
        }
    }
    Ok(updated)
}
