// [cite:engine_graph]
//! Zero-allocation Graph Laplacian spectral invariants (algebraic connectivity / Fiedler eigenvalue
//! and eigenvector) backed by `engine_linalg::symmetric_eigen_jacobi`.

use crate::csr::{validate_output_len, validate_square_weighted};
use crate::error::GraphError;
use crate::shortest_path::validate_non_negative_weights;
use engine_linalg::{mat_idx, symmetric_eigen_jacobi, symmetric_eigen_workspace_len};
use math_memory::{ArenaLayout, SolverWorkspace};
use math_scalars::csr::CsrView;

/// Spectral summary of the symmetric combinatorial graph Laplacian $L = D - A$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FiedlerResult {
    /// Smallest eigenvalue $\lambda_1(L)$ (zero up to numerical tolerance for any graph).
    pub lambda_min: f64,
    /// Second-smallest eigenvalue $\lambda_2(L)$ (Fiedler algebraic connectivity; $> 0$ iff connected).
    pub algebraic_connectivity: f64,
    /// Largest eigenvalue $\lambda_n(L)$ (spectral radius of $L$).
    pub lambda_max: f64,
}

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`laplacian_fiedler_into`]
/// on `num_nodes` vertices.
#[inline]
#[must_use]
pub fn laplacian_spectral_workspace_bytes(num_nodes: usize) -> usize {
    let Some(n2) = num_nodes.checked_mul(num_nodes) else {
        return usize::MAX;
    };
    let eigen_scalars = symmetric_eigen_workspace_len(num_nodes);
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<f64>(n2).is_ok()
        && layout.reserve::<f64>(num_nodes).is_ok()
        && layout.reserve::<f64>(n2).is_ok()
        && layout.reserve::<f64>(eigen_scalars).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

fn assemble_symmetric_laplacian(graph: CsrView<'_, f64>, n: usize, lap: &mut [f64]) {
    lap.fill(0.0);
    for u in 0..n {
        let (cols, vals) = graph.row_entries(u);
        for (&v, &w) in cols.iter().zip(vals.iter()) {
            if u == v {
                continue;
            }
            let half = 0.5 * w;
            lap[mat_idx(u, v, n)] -= half;
            lap[mat_idx(v, u, n)] -= half;
            lap[mat_idx(u, u, n)] += half;
            lap[mat_idx(v, v, n)] += half;
        }
    }
}

fn find_fiedler_indices(eigvals: &[f64]) -> (usize, usize, usize) {
    let mut min1_idx = 0usize;
    let mut min2_idx = 1usize;
    if eigvals[min2_idx] < eigvals[min1_idx] {
        core::mem::swap(&mut min1_idx, &mut min2_idx);
    }
    let mut max_idx = min2_idx;
    for (i, &val) in eigvals.iter().enumerate().skip(2) {
        if val < eigvals[min1_idx] {
            min2_idx = min1_idx;
            min1_idx = i;
        } else if val < eigvals[min2_idx] {
            min2_idx = i;
        }
        if val > eigvals[max_idx] {
            max_idx = i;
        }
    }
    (min1_idx, min2_idx, max_idx)
}

/// Computes the algebraic connectivity $\lambda_2(L)$ and unit Fiedler eigenvector of the
/// symmetrized combinatorial graph Laplacian $L = D - \frac{1}{2}(A + A^\top)$ via cyclic Jacobi
/// eigendecomposition in `engine_linalg` with zero heap allocations.
///
/// The Fiedler vector is written into `fiedler_vector[..n]` with canonical sign (first component
/// with $|v_i| > 10^{-12}$ is positive).
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Symmetrizing $\frac{1}{2}(A + A^\top)$ guarantees $L = L^\top \succeq 0$ for both directed and
/// undirected CSR inputs; cyclic Jacobi rotations guarantee orthogonal eigenvectors to machine precision.
///
/// # Domain of Validity
/// `graph` must be square with `nrows >= 2` and finite non-negative weights, and
/// `fiedler_vector.len() >= nrows`.
#[verified_engine::verified]
pub fn laplacian_fiedler_into(
    graph: CsrView<'_, f64>,
    fiedler_vector: &mut [f64],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<FiedlerResult, GraphError> {
    let n = validate_square_weighted(graph)?;
    if n < 2 {
        return Err(GraphError::DimensionMismatch {
            expected: 2,
            actual: n,
        });
    }
    validate_output_len(fiedler_vector.len(), n)?;
    validate_non_negative_weights(graph.values())?;

    let n2 = n.checked_mul(n).ok_or(GraphError::DimensionMismatch {
        expected: usize::MAX,
        actual: n,
    })?;
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let lap = cur.alloc_slice::<f64>(n2)?;
    let eigvals = cur.alloc_slice::<f64>(n)?;
    let eigvecs = cur.alloc_slice::<f64>(n2)?;
    let mut eigen_ws = cur.into_arena();
    assemble_symmetric_laplacian(graph, n, lap);

    let max_sweeps = (n * 4).max(64);
    symmetric_eigen_jacobi(lap, n, eigvals, eigvecs, max_sweeps, &mut eigen_ws)?;

    let (min1_idx, min2_idx, max_idx) = find_fiedler_indices(eigvals);
    let mut sign = 1.0_f64;
    for r in 0..n {
        let val = eigvecs[mat_idx(r, min2_idx, n)];
        if val.abs() > 1e-12 {
            if val < 0.0 {
                sign = -1.0;
            }
            break;
        }
    }
    for r in 0..n {
        fiedler_vector[r] = sign * eigvecs[mat_idx(r, min2_idx, n)];
    }
    Ok(FiedlerResult {
        lambda_min: eigvals[min1_idx],
        algebraic_connectivity: eigvals[min2_idx],
        lambda_max: eigvals[max_idx],
    })
}
