// [cite:engine_graph]
//! Zero-allocation Bellman-Ford single-source shortest paths with reachable negative-cycle detection.

use crate::csr::{NO_VERTEX, validate_output_len, validate_square_weighted, validate_vertex};
use crate::error::GraphError;
use crate::shortest_path::validate_finite_weights;
use math_memory::SolverWorkspace;
use math_scalars::csr::CsrView;

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`bellman_ford_into`].
#[inline]
#[must_use]
pub const fn bellman_ford_workspace_bytes(_num_nodes: usize) -> usize {
    0
}

fn relax_all_edges(
    graph: CsrView<'_, f64>,
    n: usize,
    dist: &mut [f64],
    parent: &mut [usize],
) -> Result<bool, GraphError> {
    let mut changed = false;
    for u in 0..n {
        let du = dist[u];
        if !du.is_finite() {
            continue;
        }
        let (cols, vals) = graph.row_entries(u);
        for (&v, &w) in cols.iter().zip(vals.iter()) {
            let cand = du + w;
            if !cand.is_finite() {
                return Err(GraphError::NumericalInstability {
                    reason: "Bellman-Ford path distance overflowed finite f64 range",
                });
            }
            if cand < dist[v] {
                dist[v] = cand;
                parent[v] = u;
                changed = true;
            }
        }
    }
    Ok(changed)
}

/// Computes single-source shortest paths $d(s, v)$ allowing negative edge weights via Bellman-Ford
/// relaxation in $O(|V||E|)$ time with zero heap allocations.
///
/// Returns [`GraphError::NegativeCycle`] if a negative-weight cycle is reachable from `source`.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Early termination stops once a full pass produces no relaxations; the `|V|`-th pass certifies
/// absence of reachable negative cycles.
///
/// # Domain of Validity
/// `graph` must be square with finite edge weights, `source < nrows`, and `dist`, `parent` must
/// have length at least `nrows`.
#[verified_engine::verified]
pub fn bellman_ford_into(
    graph: CsrView<'_, f64>,
    source: usize,
    dist: &mut [f64],
    parent: &mut [usize],
    _ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), GraphError> {
    let n = validate_square_weighted(graph)?;
    validate_vertex(source, n)?;
    validate_output_len(dist.len(), n)?;
    validate_output_len(parent.len(), n)?;
    validate_finite_weights(graph.values())?;

    dist[..n].fill(f64::INFINITY);
    parent[..n].fill(NO_VERTEX);
    dist[source] = 0.0;

    for _ in 0..n.saturating_sub(1) {
        if !relax_all_edges(graph, n, dist, parent)? {
            return Ok(());
        }
    }
    if relax_all_edges(graph, n, dist, parent)? {
        return Err(GraphError::NegativeCycle);
    }
    Ok(())
}
