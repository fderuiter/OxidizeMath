// [cite:engine_pde]
//! `#![no_std]` zero-allocation P1 cotangent-weight unstructured triangular Finite Element Method
//! (`CotangentFemSolver`) over [`engine_linalg::CsrMatrixView`] and [`engine_linalg::cg_solve`].

use crate::error::PdeError;
use crate::poisson::PoissonReport;
use engine_linalg::{CsrMatrixView, cg_solve, cg_workspace_len};
use math_memory::SolverWorkspace;

/// `#![no_std]` zero-allocation P1 cotangent-weight Finite Element Method solver over
/// [`engine_linalg::CsrMatrixView`].
///
/// Assembles the symmetric positive-definite cotangent stiffness matrix $K$ and lumped nodal load
/// vector $b$ for $-\nabla^2 u = f$ (i.e. $\nabla^2 u = -f$, matching [`crate::PoissonSolver`]
/// convention when passed `-rhs`) on unstructured 2D triangular meshes, applies symmetric Dirichlet
/// elimination, and solves via [`engine_linalg::cg_solve`].
///
/// Reference: MacNeal (1949); Pinkall & Polthier (1993), *Computing Discrete Minimal Surfaces and
/// Their Conjugates*, DOI: 10.1080/10586458.1993.10504266;
/// [`docs/math_specs/engine_pde.md`](../../../../docs/math_specs/engine_pde.md).
///
/// # Stability
/// On Delaunay / non-obtuse triangulations, all cotangent weights are non-negative so $K$ is a
/// symmetric M-matrix satisfying the discrete maximum principle; with at least one Dirichlet node,
/// the symmetrically eliminated system is strictly SPD and CG converges monotonically in $A$-norm.
///
/// # Domain of Validity
/// Requires non-degenerate triangles ($2 |A| > 0$), finite coordinates/loads, valid vertex indices,
/// and CSR scratch buffers sized to at least [`Self::max_csr_nnz`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CotangentFemSolver {
    tol: f64,
    max_iters: usize,
}

impl CotangentFemSolver {
    /// Fallibly constructs a [`CotangentFemSolver`] with CG tolerance `tol` and iteration cap `max_iters`.
    pub fn try_new(tol: f64, max_iters: usize) -> Result<Self, PdeError> {
        if !(tol > 0.0 && tol.is_finite()) {
            return Err(PdeError::InvalidParameter { parameter: "tol" });
        }
        if max_iters == 0 {
            return Err(PdeError::InvalidParameter {
                parameter: "max_iters",
            });
        }
        Ok(Self { tol, max_iters })
    }

    /// Upper bound on CSR non-zero buffer capacity (`num_vertices + 6 * num_triangles`) required by
    /// [`Self::assemble_cotangent_poisson`] and [`Self::solve_poisson_mesh`].
    #[inline]
    #[must_use]
    pub const fn max_csr_nnz(num_vertices: usize, num_triangles: usize) -> usize {
        num_vertices + 6 * num_triangles
    }

    /// Minimum [`SolverWorkspace`] `f64` capacity required for CG solves of `num_vertices` unknowns.
    #[inline]
    #[must_use]
    pub const fn scratch_len(num_vertices: usize) -> usize {
        cg_workspace_len(num_vertices)
    }

    /// Solves a pre-assembled SPD CSR linear system $K u = b$ via [`engine_linalg::cg_solve`].
    #[verified_engine::verified]
    pub fn solve_csr(
        &self,
        stiffness: &CsrMatrixView<'_, f64>,
        rhs: &[f64],
        u: &mut [f64],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<PoissonReport, PdeError> {
        let rep = cg_solve(stiffness, rhs, u, self.tol, self.max_iters, workspace)?;
        Ok(PoissonReport {
            iterations: rep.iterations,
            residual_norm: rep.residual_norm,
        })
    }

    /// Assembles the P1 cotangent stiffness CSR matrix and load vector for $-\nabla^2 u = f$
    /// with symmetric Dirichlet elimination into caller-provided buffers, returning the compacted `nnz`.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn assemble_cotangent_poisson(
        vertices: &[[f64; 2]],
        triangles: &[[usize; 3]],
        source_nodal: &[f64],
        dirichlet_mask: &[bool],
        dirichlet_values: &[f64],
        row_ptr: &mut [usize],
        col_ind: &mut [usize],
        values: &mut [f64],
        rhs_out: &mut [f64],
    ) -> Result<usize, PdeError> {
        let n = vertices.len();
        validate_mesh_buffers(
            n,
            triangles.len(),
            source_nodal.len(),
            dirichlet_mask.len(),
            dirichlet_values.len(),
            row_ptr.len(),
            col_ind.len(),
            values.len(),
            rhs_out.len(),
        )?;
        let cap = build_raw_sparsity(n, triangles, row_ptr, col_ind)?;
        values[..cap].fill(0.0);
        rhs_out[..n].fill(0.0);
        let nnz = compact_csr_pattern(n, row_ptr, col_ind);
        values[..nnz].fill(0.0);

        accumulate_elements(
            vertices,
            triangles,
            source_nodal,
            &row_ptr[..=n],
            &col_ind[..nnz],
            &mut values[..nnz],
            &mut rhs_out[..n],
        )?;
        apply_symmetric_dirichlet(
            n,
            dirichlet_mask,
            dirichlet_values,
            &row_ptr[..=n],
            &col_ind[..nnz],
            &mut values[..nnz],
            &mut rhs_out[..n],
        );
        Ok(nnz)
    }

    /// Assembles and solves $-\nabla^2 u = \text{source\_nodal}$ on an unstructured triangular mesh
    /// with zero heap allocations.
    #[allow(clippy::too_many_arguments)]
    #[verified_engine::verified]
    pub fn solve_poisson_mesh(
        &self,
        vertices: &[[f64; 2]],
        triangles: &[[usize; 3]],
        source_nodal: &[f64],
        dirichlet_mask: &[bool],
        dirichlet_values: &[f64],
        u: &mut [f64],
        row_ptr: &mut [usize],
        col_ind: &mut [usize],
        values: &mut [f64],
        rhs_scratch: &mut [f64],
        workspace: &mut (impl SolverWorkspace + ?Sized),
    ) -> Result<PoissonReport, PdeError> {
        let n = vertices.len();
        if u.len() < n {
            return Err(PdeError::BufferTooSmall {
                buffer: "u",
                required: n,
                actual: u.len(),
            });
        }
        let nnz = Self::assemble_cotangent_poisson(
            vertices,
            triangles,
            source_nodal,
            dirichlet_mask,
            dirichlet_values,
            row_ptr,
            col_ind,
            values,
            rhs_scratch,
        )?;
        for i in 0..n {
            if dirichlet_mask[i] {
                u[i] = dirichlet_values[i];
            }
        }
        let csr = CsrMatrixView::new(n, n, &row_ptr[..=n], &col_ind[..nnz], &values[..nnz])?;
        self.solve_csr(&csr, &rhs_scratch[..n], &mut u[..n], workspace)
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_mesh_buffers(
    n: usize,
    n_tris: usize,
    src_len: usize,
    mask_len: usize,
    dval_len: usize,
    rp_len: usize,
    ci_len: usize,
    val_len: usize,
    rhs_len: usize,
) -> Result<(), PdeError> {
    if n < 3 {
        return Err(PdeError::InvalidGridDimension { axis: "n", size: n });
    }
    if n_tris == 0 {
        return Err(PdeError::InvalidParameter {
            parameter: "triangle",
        });
    }
    let max_nnz = CotangentFemSolver::max_csr_nnz(n, n_tris);
    for (buffer, required, actual) in [
        ("rhs", n, src_len),
        ("dirichlet_mask", n, mask_len),
        ("dirichlet_values", n, dval_len),
        ("row_ptr", n + 1, rp_len),
        ("col_ind", max_nnz, ci_len),
        ("values", max_nnz, val_len),
        ("dst", n, rhs_len),
    ] {
        if actual < required {
            return Err(PdeError::BufferTooSmall {
                buffer,
                required,
                actual,
            });
        }
    }
    Ok(())
}

fn build_raw_sparsity(
    n: usize,
    triangles: &[[usize; 3]],
    row_ptr: &mut [usize],
    col_ind: &mut [usize],
) -> Result<usize, PdeError> {
    row_ptr[..=n].fill(0);
    for r in 0..n {
        row_ptr[r + 1] = 1; // diagonal entry
    }
    for &[i, j, k] in triangles {
        if i >= n || j >= n || k >= n {
            return Err(PdeError::IndexOutOfBounds {
                axis: "n",
                index: i.max(j).max(k),
                len: n,
            });
        }
        row_ptr[i + 1] += 2;
        row_ptr[j + 1] += 2;
        row_ptr[k + 1] += 2;
    }
    for r in 0..n {
        row_ptr[r + 1] += row_ptr[r];
    }
    let total = row_ptr[n];
    // Use row_ptr[r] as start and fill via a local cursor per row using col_ind[..total]
    // First place diagonal at the start of each row, then track fill counts in row_ptr[..n]
    // by shifting temporarily: store write heads in-place by scanning.
    // Simpler: fill col_ind with usize::MAX sentinel, insert sequentially? No, we have row_ptr!
    // We can track how many slots filled per row by scanning from row_ptr[r]..row_ptr[r+1] using sentinel!
    col_ind[..total].fill(usize::MAX);
    for r in 0..n {
        col_ind[row_ptr[r]] = r;
    }
    let mut insert = |row: usize, col: usize| {
        for slot in &mut col_ind[row_ptr[row]..row_ptr[row + 1]] {
            if *slot == usize::MAX {
                *slot = col;
                return;
            }
        }
    };
    for &[i, j, k] in triangles {
        insert(i, j);
        insert(i, k);
        insert(j, i);
        insert(j, k);
        insert(k, i);
        insert(k, j);
    }
    Ok(total)
}

fn compact_csr_pattern(n: usize, row_ptr: &mut [usize], col_ind: &mut [usize]) -> usize {
    let mut write_pos = 0;
    let mut prev_start = row_ptr[0];
    row_ptr[0] = 0;
    for r in 0..n {
        let end = row_ptr[r + 1];
        let slice = &mut col_ind[prev_start..end];
        slice.sort_unstable();
        let mut last = usize::MAX;
        for idx in prev_start..end {
            let col = col_ind[idx];
            if col != usize::MAX && col != last {
                col_ind[write_pos] = col;
                write_pos += 1;
                last = col;
            }
        }
        prev_start = end;
        row_ptr[r + 1] = write_pos;
    }
    write_pos
}

#[inline]
fn add_csr_entry(
    row: usize,
    col: usize,
    delta: f64,
    row_ptr: &[usize],
    col_ind: &[usize],
    values: &mut [f64],
) {
    let start = row_ptr[row];
    let end = row_ptr[row + 1];
    if let Ok(rel) = col_ind[start..end].binary_search(&col) {
        values[start + rel] += delta;
    }
}

fn accumulate_elements(
    vertices: &[[f64; 2]],
    triangles: &[[usize; 3]],
    source_nodal: &[f64],
    row_ptr: &[usize],
    col_ind: &[usize],
    values: &mut [f64],
    rhs: &mut [f64],
) -> Result<(), PdeError> {
    for &[i, j, k] in triangles {
        let pi = vertices[i];
        let pj = vertices[j];
        let pk = vertices[k];
        let two_area =
            ((pj[0] - pi[0]) * (pk[1] - pi[1]) - (pj[1] - pi[1]) * (pk[0] - pi[0])).abs();
        if !(two_area > 0.0 && two_area.is_finite()) {
            return Err(PdeError::InvalidParameter {
                parameter: "triangle",
            });
        }
        let area_third = two_area / 6.0;
        rhs[i] += area_third * source_nodal[i];
        rhs[j] += area_third * source_nodal[j];
        rhs[k] += area_third * source_nodal[k];

        let dot_k = (pi[0] - pk[0]) * (pj[0] - pk[0]) + (pi[1] - pk[1]) * (pj[1] - pk[1]);
        let dot_i = (pj[0] - pi[0]) * (pk[0] - pi[0]) + (pj[1] - pi[1]) * (pk[1] - pi[1]);
        let dot_j = (pk[0] - pj[0]) * (pi[0] - pj[0]) + (pk[1] - pj[1]) * (pi[1] - pj[1]);
        let inv_2a = 0.5 / two_area;
        for (a, b, w) in [
            (i, j, dot_k * inv_2a),
            (j, k, dot_i * inv_2a),
            (k, i, dot_j * inv_2a),
        ] {
            add_csr_entry(a, a, w, row_ptr, col_ind, values);
            add_csr_entry(b, b, w, row_ptr, col_ind, values);
            add_csr_entry(a, b, -w, row_ptr, col_ind, values);
            add_csr_entry(b, a, -w, row_ptr, col_ind, values);
        }
    }
    Ok(())
}

fn apply_symmetric_dirichlet(
    n: usize,
    dirichlet_mask: &[bool],
    dirichlet_values: &[f64],
    row_ptr: &[usize],
    col_ind: &[usize],
    values: &mut [f64],
    rhs: &mut [f64],
) {
    for r in 0..n {
        let start = row_ptr[r];
        let end = row_ptr[r + 1];
        if dirichlet_mask[r] {
            for idx in start..end {
                values[idx] = if col_ind[idx] == r { 1.0 } else { 0.0 };
            }
            rhs[r] = dirichlet_values[r];
        } else {
            for idx in start..end {
                let c = col_ind[idx];
                if dirichlet_mask[c] {
                    rhs[r] -= values[idx] * dirichlet_values[c];
                    values[idx] = 0.0;
                }
            }
        }
    }
}
