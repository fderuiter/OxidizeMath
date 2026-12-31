// [cite:engine_graph]
//! Zero-allocation All-Pairs Shortest Paths (APSP): Floyd-Warshall ($O(|V|^3)$) and multi-source
//! Dijkstra ($O(|V|(|V| + |E|)\log|V|)$).

use crate::csr::{validate_output_len, validate_square_weighted};
use crate::error::GraphError;
use crate::heap::IndexedMinHeap;
use crate::shortest_path::dijkstra::{dijkstra_with_scratch, dijkstra_workspace_bytes};
use crate::shortest_path::{validate_finite_weights, validate_non_negative_weights};
use math_memory::{ArenaLayout, SolverWorkspace};
use math_scalars::csr::CsrView;
use math_scalars::{MatrixViewMut, RowCol};

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`apsp_floyd_warshall_into`].
#[inline]
#[must_use]
pub const fn apsp_floyd_warshall_workspace_bytes(_num_nodes: usize) -> usize {
    0
}

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`apsp_dijkstra_into`] on `num_nodes` vertices.
#[inline]
#[must_use]
pub fn apsp_dijkstra_workspace_bytes(num_nodes: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<f64>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok();
    if ok {
        layout
            .total_bytes()
            .max(dijkstra_workspace_bytes(num_nodes))
    } else {
        usize::MAX
    }
}

fn floyd_warshall_relax_pivot(
    mat: &mut MatrixViewMut<'_, f64>,
    n: usize,
    k: usize,
) -> Result<(), GraphError> {
    for i in 0..n {
        let dik = mat[RowCol::new(i, k)];
        if !dik.is_finite() {
            continue;
        }
        for j in 0..n {
            let dkj = mat[RowCol::new(k, j)];
            if !dkj.is_finite() {
                continue;
            }
            let cand = dik + dkj;
            if !cand.is_finite() {
                return Err(GraphError::NumericalInstability {
                    reason: "Floyd-Warshall path distance overflowed finite f64 range",
                });
            }
            let cell = &mut mat[RowCol::new(i, j)];
            if cand < *cell {
                *cell = cand;
            }
        }
    }
    Ok(())
}

/// Computes All-Pairs Shortest Path distances $D_{ij} = \min_{P: i \rightsquigarrow j} w(P)$ via
/// Floyd-Warshall dynamic programming in $O(|V|^3)$ time with zero heap allocations.
///
/// Writes the row-major `n x n` distance matrix into `dist_matrix[..n * n]`. Returns
/// [`GraphError::NegativeCycle`] if any diagonal entry becomes strictly negative.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Handles parallel edges by retaining the minimum edge weight per `(u, v)` pair; detects negative cycles via $D_{ii} < 0$.
///
/// # Domain of Validity
/// `graph` must be square with finite weights and `dist_matrix.len() >= nrows * nrows`.
#[verified_engine::verified]
pub fn apsp_floyd_warshall_into(
    graph: CsrView<'_, f64>,
    dist_matrix: &mut [f64],
    _ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), GraphError> {
    let n = validate_square_weighted(graph)?;
    let total = n.checked_mul(n).ok_or(GraphError::DimensionMismatch {
        expected: usize::MAX,
        actual: dist_matrix.len(),
    })?;
    validate_output_len(dist_matrix.len(), total)?;
    validate_finite_weights(graph.values())?;

    dist_matrix[..total].fill(f64::INFINITY);
    let mut mat = MatrixViewMut::new(&mut dist_matrix[..total], n, n);
    for i in 0..n {
        mat[RowCol::new(i, i)] = 0.0;
    }
    for u in 0..n {
        let (cols, vals) = graph.row_entries(u);
        for (&v, &w) in cols.iter().zip(vals.iter()) {
            let cell = &mut mat[RowCol::new(u, v)];
            if w < *cell {
                *cell = w;
            }
        }
    }
    for k in 0..n {
        floyd_warshall_relax_pivot(&mut mat, n, k)?;
    }
    for i in 0..n {
        if mat[RowCol::new(i, i)] < 0.0 {
            return Err(GraphError::NegativeCycle);
        }
    }
    Ok(())
}

/// Computes All-Pairs Shortest Path distances for non-negative sparse graphs by running
/// [`super::dijkstra_into`] from every vertex $s \in \{0, \dots, n-1\}$ in $O(|V|(|V| + |E|)\log|V|)$ time.
///
/// Writes row `s` into `dist_matrix[s * n .. (s + 1) * n]` with zero heap allocations.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Reuses a single `SolverWorkspace` frame across all `n` Dijkstra runs.
///
/// # Domain of Validity
/// `graph` must be square with finite non-negative weights and `dist_matrix.len() >= nrows * nrows`.
#[verified_engine::verified]
pub fn apsp_dijkstra_into(
    graph: CsrView<'_, f64>,
    dist_matrix: &mut [f64],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), GraphError> {
    let n = validate_square_weighted(graph)?;
    let total = n.checked_mul(n).ok_or(GraphError::DimensionMismatch {
        expected: usize::MAX,
        actual: dist_matrix.len(),
    })?;
    validate_output_len(dist_matrix.len(), total)?;
    validate_non_negative_weights(graph.values())?;

    if n == 0 {
        return Ok(());
    }
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let parent = cur.alloc_slice::<usize>(n)?;
    let keys = cur.alloc_slice::<f64>(n)?;
    let heap_buf = cur.alloc_slice::<usize>(n)?;
    let pos_buf = cur.alloc_slice::<usize>(n)?;
    let mut heap = IndexedMinHeap::new(keys, heap_buf, pos_buf);
    for (s, row) in dist_matrix[..total].chunks_exact_mut(n).enumerate() {
        dijkstra_with_scratch(graph, n, s, row, parent, &mut heap);
    }
    Ok(())
}
