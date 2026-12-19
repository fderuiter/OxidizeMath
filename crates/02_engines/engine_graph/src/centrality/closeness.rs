// [cite:engine_graph]
//! Zero-allocation exact unweighted BFS closeness centrality and graph diameter over
//! [`CsrStructureView`].

use crate::csr::{NO_VERTEX, validate_output_len, validate_square_structure};
use crate::error::GraphError;
use math_memory::{ArenaLayout, SolverWorkspace};
use math_scalars::csr::CsrStructureView;

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for
/// [`closeness_centrality_into`] and [`graph_diameter_into`] on `num_nodes` vertices.
#[inline]
#[must_use]
pub fn closeness_diameter_workspace_bytes(num_nodes: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let ok =
        layout.reserve::<usize>(num_nodes).is_ok() && layout.reserve::<usize>(num_nodes).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

fn bfs_distances_from(
    graph: CsrStructureView<'_>,
    n: usize,
    source: usize,
    dist: &mut [usize],
    queue: &mut [usize],
) -> (usize, usize, usize) {
    dist[..n].fill(NO_VERTEX);
    dist[source] = 0;
    queue[0] = source;
    let mut qh = 0usize;
    let mut qt = 1usize;
    let mut sum_dist = 0usize;
    let mut max_dist = 0usize;

    while qh < qt {
        let u = queue[qh];
        qh += 1;
        let du = dist[u];
        sum_dist += du;
        if du > max_dist {
            max_dist = du;
        }
        let next_d = du + 1;
        for &v in graph.row_cols(u) {
            if dist[v] == NO_VERTEX {
                dist[v] = next_d;
                queue[qt] = v;
                qt += 1;
            }
        }
    }
    (qt, sum_dist, max_dist)
}

/// Computes exact unweighted closeness centrality for every vertex in $O(|V|(|V| + |E|))$ time
/// with zero heap allocations by reusing a single BFS queue and distance array in `ws`.
///
/// Uses Wasserman-Faust normalization:
/// $$C(u) = \frac{r_u}{\sum_{v \in R(u)} d(u, v)} \cdot \frac{r_u}{|V| - 1}$$
/// where $r_u = |R(u)| - 1$ is the number of reachable vertices other than $u$. On connected
/// graphs ($r_u = |V| - 1$), this simplifies to the standard $(|V| - 1) / \sum_v d(u, v)$.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Exact integer BFS distance accumulation per source vertex; isolated vertices receive `0.0`.
///
/// # Domain of Validity
/// `graph` must be square and `out.len() >= nrows`.
#[verified_engine::verified]
pub fn closeness_centrality_into(
    graph: CsrStructureView<'_>,
    out: &mut [f64],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), GraphError> {
    let n = validate_square_structure(graph)?;
    validate_output_len(out.len(), n)?;
    if n <= 1 {
        out[..n].fill(0.0);
        return Ok(());
    }

    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let dist = cur.alloc_slice::<usize>(n)?;
    let queue = cur.alloc_slice::<usize>(n)?;
    let denom_n = (n - 1) as f64;

    for (s, slot) in out[..n].iter_mut().enumerate() {
        let (visited, sum_dist, _) = bfs_distances_from(graph, n, s, dist, queue);
        let reachable = visited.saturating_sub(1);
        if reachable == 0 || sum_dist == 0 {
            *slot = 0.0;
        } else {
            let r = reachable as f64;
            *slot = (r / (sum_dist as f64)) * (r / denom_n);
        }
    }
    Ok(())
}

/// Computes the exact unweighted graph diameter $\operatorname{diam}(G) = \max_{u, v \in V} d(u, v)$
/// via multi-source BFS in $O(|V|(|V| + |E|))$ time with zero heap allocations.
///
/// Returns `Ok(None)` if `graph` is empty or not strongly/fully connected, `Ok(Some(0))` for a
/// 1-vertex graph, and `Ok(Some(d))` otherwise.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Exact integer BFS eccentricity maximization with zero floating-point rounding or heap allocation.
///
/// # Domain of Validity
/// `graph` must be square (`nrows == ncols`).
#[verified_engine::verified]
pub fn graph_diameter_into(
    graph: CsrStructureView<'_>,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<Option<usize>, GraphError> {
    let n = validate_square_structure(graph)?;
    if n == 0 {
        return Ok(None);
    }
    if n == 1 {
        return Ok(Some(0));
    }

    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let dist = cur.alloc_slice::<usize>(n)?;
    let queue = cur.alloc_slice::<usize>(n)?;
    let mut diameter = 0usize;

    for s in 0..n {
        let (visited, _, max_d) = bfs_distances_from(graph, n, s, dist, queue);
        if visited < n {
            return Ok(None);
        }
        if max_d > diameter {
            diameter = max_d;
        }
    }
    Ok(Some(diameter))
}
