// [cite:engine_graph]
//! Zero-allocation binary-heap Dijkstra single-source shortest paths over [`CsrView`].

use crate::csr::{NO_VERTEX, validate_output_len, validate_square_weighted, validate_vertex};
use crate::error::GraphError;
use crate::heap::IndexedMinHeap;
use crate::shortest_path::validate_non_negative_weights;
use math_memory::{ArenaLayout, SolverWorkspace};
use math_scalars::csr::CsrView;

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`dijkstra_into`] on `num_nodes` vertices.
#[inline]
#[must_use]
pub fn dijkstra_workspace_bytes(num_nodes: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<f64>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

/// Internal Dijkstra kernel operating on pre-carved scratch slices.
pub(crate) fn dijkstra_with_scratch(
    graph: CsrView<'_, f64>,
    n: usize,
    source: usize,
    dist: &mut [f64],
    parent: &mut [usize],
    heap: &mut IndexedMinHeap<'_>,
) {
    dist[..n].fill(f64::INFINITY);
    parent[..n].fill(NO_VERTEX);
    heap.clear();

    dist[source] = 0.0;
    heap.push_or_decrease(source, 0.0);

    while let Some((u, du)) = heap.pop_min() {
        if du > dist[u] {
            continue;
        }
        let (cols, vals) = graph.row_entries(u);
        for (&v, &w) in cols.iter().zip(vals.iter()) {
            let cand = du + w;
            if cand < dist[v] {
                dist[v] = cand;
                parent[v] = u;
                heap.push_or_decrease(v, cand);
            }
        }
    }
}

/// Computes single-source shortest path distances $d(s, v) = \min_{P: s \rightsquigarrow v} \sum_{e \in P} w(e)$
/// via indexed binary-heap Dijkstra in $O((|V| + |E|)\log |V|)$ time with zero heap allocations.
///
/// Unreachable vertices receive `f64::INFINITY` in `dist` and `NO_VERTEX` in `parent`.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Strictly non-negative weights prevent edge relaxation cycles; indexed decrease-key bounds heap size to `|V|`.
///
/// # Domain of Validity
/// `graph` must be square with finite non-negative weights (`w >= 0.0`), `source < nrows`, and
/// `dist.len() >= nrows`, `parent.len() >= nrows`.
#[verified_engine::verified]
pub fn dijkstra_into(
    graph: CsrView<'_, f64>,
    source: usize,
    dist: &mut [f64],
    parent: &mut [usize],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), GraphError> {
    let n = validate_square_weighted(graph)?;
    validate_vertex(source, n)?;
    validate_output_len(dist.len(), n)?;
    validate_output_len(parent.len(), n)?;
    validate_non_negative_weights(graph.values())?;

    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let keys = cur.alloc_slice::<f64>(n)?;
    let heap_buf = cur.alloc_slice::<usize>(n)?;
    let pos_buf = cur.alloc_slice::<usize>(n)?;
    let mut heap = IndexedMinHeap::new(keys, heap_buf, pos_buf);
    dijkstra_with_scratch(graph, n, source, dist, parent, &mut heap);
    Ok(())
}
