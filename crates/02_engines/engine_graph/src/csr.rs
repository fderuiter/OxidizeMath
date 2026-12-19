// [cite:engine_graph]
//! Compressed Sparse Row (CSR) zero-copy views and optional `alloc` graph builders.

#[cfg(feature = "alloc")]
use alloc::vec;
#[cfg(feature = "alloc")]
use math_scalars::csr::csr_prefix_sum_and_cursors;
pub use math_scalars::csr::{CsrError, validate_csr_slices, validate_csr_structure};
pub use math_scalars::csr::{CsrStructureView, CsrView};

#[cfg(feature = "alloc")]
pub use math_scalars::csr::{CsrGraph, build_undirected_csr_last_wins, coalesce_directed_csr_sum};

use crate::error::GraphError;

/// Sentinel index indicating no parent, unmatched vertex, or unreachable node.
pub const NO_VERTEX: usize = usize::MAX;

/// Validates that a `CsrStructureView` represents a square `n x n` graph topology.
#[inline]
pub(crate) fn validate_square_structure(graph: CsrStructureView<'_>) -> Result<usize, GraphError> {
    if graph.nrows() != graph.ncols() {
        return Err(GraphError::DimensionMismatch {
            expected: graph.nrows(),
            actual: graph.ncols(),
        });
    }
    Ok(graph.nrows())
}

/// Validates that a weighted `CsrView` represents a square `n x n` graph.
#[inline]
pub(crate) fn validate_square_weighted<T>(graph: CsrView<'_, T>) -> Result<usize, GraphError> {
    validate_square_structure(graph.structure())
}

/// Validates that `vertex < num_nodes`.
#[inline]
pub(crate) fn validate_vertex(vertex: usize, num_nodes: usize) -> Result<(), GraphError> {
    if vertex >= num_nodes {
        return Err(GraphError::InvalidVertex { vertex, num_nodes });
    }
    Ok(())
}

/// Validates that an output slice has at least `required` elements.
#[inline]
pub(crate) fn validate_output_len(available: usize, required: usize) -> Result<(), GraphError> {
    if available < required {
        return Err(GraphError::InsufficientOutput {
            required,
            available,
        });
    }
    Ok(())
}

/// Builds a directed weighted [`CsrGraph<f64>`] from `(u, v, weight)` triples (`alloc` feature).
///
/// Preserves edge order within each row and validates vertex bounds and finiteness.
///
/// # Stability
/// Deterministic $O(|V| + |E|)$ two-pass counting-sort CSR construction.
///
/// # Domain of Validity
/// Every edge must satisfy `u < num_nodes`, `v < num_nodes`, and `weight.is_finite()`.
#[cfg(feature = "alloc")]
pub fn build_directed_csr(
    num_nodes: usize,
    edges: &[(usize, usize, f64)],
) -> Result<CsrGraph<f64>, GraphError> {
    let mut row_ptr = vec![0usize; num_nodes + 1];
    for &(u, v, w) in edges {
        validate_vertex(u, num_nodes)?;
        validate_vertex(v, num_nodes)?;
        if !w.is_finite() {
            return Err(GraphError::NegativeWeight { weight: w });
        }
        row_ptr[u + 1] += 1;
    }
    let mut cursors = vec![0usize; num_nodes];
    csr_prefix_sum_and_cursors(&mut row_ptr, &mut cursors);
    let m = edges.len();
    let mut col_ind = vec![0usize; m];
    let mut values = vec![0.0_f64; m];
    for &(u, v, w) in edges {
        let pos = cursors[u];
        col_ind[pos] = v;
        values[pos] = w;
        cursors[u] = pos + 1;
    }
    Ok(CsrGraph {
        nrows: num_nodes,
        ncols: num_nodes,
        row_ptr,
        col_ind,
        values,
        unique_edges: m,
    })
}

/// Builds an unweighted directed or symmetric undirected [`CsrGraph<f64>`] with unit weights `1.0` (`alloc` feature).
///
/// # Stability
/// Deterministic $O(|V| + |E|)$ two-pass CSR construction.
///
/// # Domain of Validity
/// Every edge `(u, v)` must satisfy `u < num_nodes` and `v < num_nodes`.
#[cfg(feature = "alloc")]
pub fn build_unweighted_csr(
    num_nodes: usize,
    edges: &[(usize, usize)],
    undirected: bool,
) -> Result<CsrGraph<f64>, GraphError> {
    let mut row_ptr = vec![0usize; num_nodes + 1];
    for &(u, v) in edges {
        validate_vertex(u, num_nodes)?;
        validate_vertex(v, num_nodes)?;
        row_ptr[u + 1] += 1;
        if undirected && u != v {
            row_ptr[v + 1] += 1;
        }
    }
    let mut cursors = vec![0usize; num_nodes];
    csr_prefix_sum_and_cursors(&mut row_ptr, &mut cursors);
    let total = row_ptr[num_nodes];
    let mut col_ind = vec![0usize; total];
    let values = vec![1.0_f64; total];
    for &(u, v) in edges {
        let pu = cursors[u];
        col_ind[pu] = v;
        cursors[u] = pu + 1;
        if undirected && u != v {
            let pv = cursors[v];
            col_ind[pv] = u;
            cursors[v] = pv + 1;
        }
    }
    Ok(CsrGraph {
        nrows: num_nodes,
        ncols: num_nodes,
        row_ptr,
        col_ind,
        values,
        unique_edges: edges.len(),
    })
}
