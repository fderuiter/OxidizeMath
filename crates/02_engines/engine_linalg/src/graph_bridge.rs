// [cite:engine_linalg]
// [cite:pure_combinatorics]
//! Zero-copy CSR graph and Laplacian adapters bridging `pure_combinatorics` with `engine_linalg`.

use crate::scalar::Scalar;
use crate::sparse::CsrMatrixView;
use crate::svd_jacobi::symmetric_eigen_jacobi;
use crate::types::{LinalgError, SolverWorkspace, mat_idx};
use pure_combinatorics::csr::CsrGraph;
use pure_combinatorics::error::CombinatoricsError;
use pure_combinatorics::laplacian::{
    combinatorial_laplacian_csr, combinatorial_laplacian_dense, normalized_laplacian_dense,
};

fn map_comb_err(err: CombinatoricsError) -> LinalgError {
    match err {
        CombinatoricsError::DimensionMismatch { .. } => LinalgError::DimensionMismatch,
        CombinatoricsError::ScratchCapacityExceeded {
            required,
            available,
        } => LinalgError::WorkspaceTooSmall {
            required,
            available,
        },
        CombinatoricsError::NonConvergence { .. } => LinalgError::NonConvergence,
        _ => LinalgError::InvalidInput,
    }
}

/// Zero-copy adapter borrowing a [`CsrGraph`]'s `row_ptr` and `col_ind` slices alongside `values`
/// as an `n x n` [`CsrMatrixView`].
/// `[cite:engine_linalg]`
pub fn csr_graph_as_matrix_view<'a, T: Scalar>(
    graph: CsrGraph<'a>,
    values: &'a [T],
) -> Result<CsrMatrixView<'a, T>, LinalgError> {
    let n = graph.num_vertices();
    if values.len() != graph.nnz() {
        return Err(LinalgError::DimensionMismatch);
    }
    CsrMatrixView::new(n, n, graph.row_ptr(), graph.col_ind(), values)
}

/// Populates the sparse combinatorial Laplacian $L = D - A$ into caller CSR buffers and returns
/// a zero-copy [`CsrMatrixView`] over the populated prefix.
/// `[cite:engine_linalg]`
pub fn csr_laplacian_into_view<'a>(
    graph: &CsrGraph<'_>,
    row_ptr_out: &'a mut [usize],
    col_ind_out: &'a mut [usize],
    values_out: &'a mut [f64],
) -> Result<CsrMatrixView<'a, f64>, LinalgError> {
    let (n, nnz) = combinatorial_laplacian_csr(graph, row_ptr_out, col_ind_out, values_out)
        .map_err(map_comb_err)?;
    CsrMatrixView::new(
        n,
        n,
        &row_ptr_out[..=n],
        &col_ind_out[..nnz],
        &values_out[..nnz],
    )
}

fn sort_eigenpairs_ascending(n: usize, eigvals: &mut [f64], eigvecs: &mut [f64]) {
    for i in 0..n {
        let mut min_idx = i;
        for j in (i + 1)..n {
            if eigvals[j] < eigvals[min_idx] {
                min_idx = j;
            }
        }
        if min_idx != i {
            eigvals.swap(i, min_idx);
            for r in 0..n {
                eigvecs.swap(mat_idx(r, i, n), mat_idx(r, min_idx, n));
            }
        }
    }
}

/// Computes the ascending spectrum and column-major orthonormal eigenvectors of $L = D - A$
/// using [`symmetric_eigen_jacobi`] with zero heap allocations.
///
/// Reference: Chung (1997), DOI: `10.1090/cbms/092`; see `docs/math_specs/engine_linalg.md` and
/// `docs/math_specs/pure_math.md`.
///
/// # Stability
///
/// Orthogonal Givens rotations preserve Frobenius norm and symmetry up to machine precision;
/// fails closed with [`LinalgError::NonConvergence`] if off-diagonal sweep residuals exceed tolerance
/// after `max_sweeps`.
///
/// # Domain of Validity
///
/// Requires `laplacian_scratch.len() >= n * n`, `eigvals.len() == n`, `eigvecs.len() == n * n`, and
/// `ws` providing at least `symmetric_eigen_workspace_len(n)` `f64` scalars.
/// `[cite:engine_linalg]`
pub fn solve_laplacian_eigen_jacobi(
    graph: &CsrGraph<'_>,
    laplacian_scratch: &mut [f64],
    eigvals: &mut [f64],
    eigvecs: &mut [f64],
    max_sweeps: usize,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), LinalgError> {
    let n = graph.num_vertices();
    let nn = n.checked_mul(n).ok_or(LinalgError::DimensionMismatch)?;
    if laplacian_scratch.len() < nn || eigvals.len() != n || eigvecs.len() != nn {
        return Err(LinalgError::DimensionMismatch);
    }
    combinatorial_laplacian_dense(graph, &mut laplacian_scratch[..nn]).map_err(map_comb_err)?;
    symmetric_eigen_jacobi(
        &laplacian_scratch[..nn],
        n,
        eigvals,
        eigvecs,
        max_sweeps,
        ws,
    )?;
    sort_eigenpairs_ascending(n, eigvals, eigvecs);
    Ok(())
}

/// Computes the ascending spectrum and orthonormal eigenvectors of $\mathcal{L} = I - D^{-1/2} A D^{-1/2}$
/// using [`symmetric_eigen_jacobi`] with zero heap allocations.
///
/// Reference: Chung (1997), DOI: `10.1090/cbms/092`; see `docs/math_specs/engine_linalg.md` and
/// `docs/math_specs/pure_math.md`.
///
/// # Stability
///
/// Isolated vertices ($d_u = 0$) map to zero rows/columns without division by zero; orthogonal Jacobi
/// sweeps maintain eigenvalue bounds in $\[0, 2\]$ up to floating-point rounding.
///
/// # Domain of Validity
///
/// Requires `laplacian_scratch.len() >= n * n`, `inv_sqrt_deg_scratch.len() >= n`,
/// `eigvals.len() == n`, `eigvecs.len() == n * n`, and `ws` holding at least `n * n` `f64` scalars.
/// `[cite:engine_linalg]`
pub fn solve_normalized_laplacian_eigen_jacobi(
    graph: &CsrGraph<'_>,
    laplacian_scratch: &mut [f64],
    inv_sqrt_deg_scratch: &mut [f64],
    eigvals: &mut [f64],
    eigvecs: &mut [f64],
    max_sweeps: usize,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), LinalgError> {
    let n = graph.num_vertices();
    let nn = n.checked_mul(n).ok_or(LinalgError::DimensionMismatch)?;
    if laplacian_scratch.len() < nn || eigvals.len() != n || eigvecs.len() != nn {
        return Err(LinalgError::DimensionMismatch);
    }
    normalized_laplacian_dense(graph, &mut laplacian_scratch[..nn], inv_sqrt_deg_scratch)
        .map_err(map_comb_err)?;
    symmetric_eigen_jacobi(
        &laplacian_scratch[..nn],
        n,
        eigvals,
        eigvecs,
        max_sweeps,
        ws,
    )?;
    sort_eigenpairs_ascending(n, eigvals, eigvecs);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::LinalgWorkspace;
    use pure_combinatorics::csr::build_petersen_graph;
    use verified_engine::engine::VerifiedEngine;

    #[test]
    fn zero_copy_csr_views_and_petersen_laplacian_jacobi_agree() {
        let mut rp = [0usize; 11];
        let mut ci = [0usize; 30];
        let mut cur = [0usize; 10];
        let g = build_petersen_graph(&mut rp, &mut ci, &mut cur).unwrap();

        let ones = [1.0f64; 30];
        let adj_view = csr_graph_as_matrix_view(g, &ones).unwrap();
        assert_eq!(adj_view.nrows(), 10);
        assert_eq!(adj_view.nnz(), 30);
        assert!(core::ptr::eq(
            adj_view.row_ptr().as_ptr(),
            g.row_ptr().as_ptr()
        ));
        assert!(core::ptr::eq(
            adj_view.col_ind().as_ptr(),
            g.col_ind().as_ptr()
        ));
        assert!(core::ptr::eq(adj_view.values().as_ptr(), ones.as_ptr()));

        let mut l_rp = [0usize; 11];
        let mut l_ci = [0usize; 40];
        let mut l_vals = [0.0f64; 40];
        let mut y = [0.0f64; 10];
        let mut lap_dense = [0.0f64; 100];
        let mut eigvals = [0.0f64; 10];
        let mut eigvecs = [0.0f64; 100];
        let mut norm_eigvals = [0.0f64; 10];
        let mut inv_deg = [0.0f64; 10];
        let mut ws_buf = [0.0f64; 128];

        let ((), _) = VerifiedEngine::run_verified(|| {
            let lap_view = csr_laplacian_into_view(&g, &mut l_rp, &mut l_ci, &mut l_vals).unwrap();
            assert_eq!(lap_view.nnz(), 40);
            lap_view.spmv(&[1.0f64; 10], &mut y).unwrap();

            let mut ws = LinalgWorkspace::new(&mut ws_buf);
            solve_laplacian_eigen_jacobi(
                &g,
                &mut lap_dense,
                &mut eigvals,
                &mut eigvecs,
                64,
                &mut ws,
            )
            .unwrap();
            solve_normalized_laplacian_eigen_jacobi(
                &g,
                &mut lap_dense,
                &mut inv_deg,
                &mut norm_eigvals,
                &mut eigvecs,
                64,
                &mut ws,
            )
            .unwrap();
        });
        assert!(y.iter().all(|&v| v.abs() < 1e-12));
        assert!(eigvals[0].abs() < 1e-11);
        assert!((eigvals[1] - 2.0).abs() < 1e-10);
        assert!((eigvals[9] - 5.0).abs() < 1e-10);
        assert!((norm_eigvals[1] - 2.0 / 3.0).abs() < 1e-10);
    }
}
