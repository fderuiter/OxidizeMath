// [cite:engine_graph]
//! Zero-allocation A\* heuristic shortest-path search over [`CsrView`].

use crate::csr::{NO_VERTEX, validate_output_len, validate_square_weighted, validate_vertex};
use crate::error::GraphError;
use crate::heap::IndexedMinHeap;
use crate::shortest_path::validate_non_negative_weights;
use math_memory::{ArenaLayout, SolverWorkspace};
use math_scalars::csr::CsrView;

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`astar_into`] on `num_nodes` vertices.
#[inline]
#[must_use]
pub fn astar_workspace_bytes(num_nodes: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<f64>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

/// Runs A\* heuristic shortest-path search from `source` to `target` with priority $f(v) = g(v) + h(v)$.
///
/// Returns `Ok(Some(cost))` if `target` is reachable (with optimal path recorded in `parent` and
/// tentative $g$-scores in `dist`), or `Ok(None)` if unreachable.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Optimal when `heuristic` is admissible ($0 \le h(v) \le d(v, t)$) and consistent
/// ($h(u) \le w(u, v) + h(v)$). Zero heap allocations via indexed binary min-heap in `ws`.
///
/// # Domain of Validity
/// `graph` must be square with finite non-negative weights, `source < nrows`, `target < nrows`,
/// `heuristic(v)` must return a finite non-negative value, and `dist`, `parent` must have length `>= nrows`.
#[verified_engine::verified]
pub fn astar_into<H>(
    graph: CsrView<'_, f64>,
    source: usize,
    target: usize,
    mut heuristic: H,
    dist: &mut [f64],
    parent: &mut [usize],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<Option<f64>, GraphError>
where
    H: FnMut(usize) -> f64,
{
    let n = validate_square_weighted(graph)?;
    validate_vertex(source, n)?;
    validate_vertex(target, n)?;
    validate_output_len(dist.len(), n)?;
    validate_output_len(parent.len(), n)?;
    validate_non_negative_weights(graph.values())?;

    dist[..n].fill(f64::INFINITY);
    parent[..n].fill(NO_VERTEX);

    let h0 = heuristic(source);
    if !h0.is_finite() || h0 < 0.0 {
        return Err(GraphError::InvalidParameter {
            name: "heuristic",
            value: h0,
        });
    }

    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let keys = cur.alloc_slice::<f64>(n)?;
    let heap_buf = cur.alloc_slice::<usize>(n)?;
    let pos_buf = cur.alloc_slice::<usize>(n)?;
    let mut heap = IndexedMinHeap::new(keys, heap_buf, pos_buf);

    dist[source] = 0.0;
    heap.push_or_decrease(source, h0);

    while let Some((u, _)) = heap.pop_min() {
        if u == target {
            return Ok(Some(dist[target]));
        }
        let gu = dist[u];
        let (cols, vals) = graph.row_entries(u);
        for (&v, &w) in cols.iter().zip(vals.iter()) {
            let cand = gu + w;
            if cand < dist[v] {
                let hv = heuristic(v);
                if !hv.is_finite() || hv < 0.0 {
                    return Err(GraphError::InvalidParameter {
                        name: "heuristic",
                        value: hv,
                    });
                }
                dist[v] = cand;
                parent[v] = u;
                heap.push_or_decrease(v, cand + hv);
            }
        }
    }
    Ok(None)
}
