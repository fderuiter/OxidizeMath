// [cite:pure_combinatorics]
//! Combinatorial ($L = D - A$) and symmetric normalized ($\mathcal{L} = I - D^{-1/2} A D^{-1/2}$) Laplacians.

use crate::csr::CsrGraph;
use crate::error::{CombResult, CombinatoricsError};
use crate::mat_idx;

/// IEEE-754 `#![no_std]` square root via exponent-halving seed and 5 Newton-Raphson iterations.
#[inline]
pub(crate) fn sqrt_f64(x: f64) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return if x < 0.0 { f64::NAN } else { x };
    }
    if x < 0.0 {
        return f64::NAN;
    }
    let (scaled, post_scale) = if x < f64::MIN_POSITIVE {
        (x * 18_014_398_509_481_984.0, 1.0 / 134_217_728.0)
    } else {
        (x, 1.0)
    };
    let mut y = f64::from_bits((scaled.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..5 {
        y = 0.5 * (y + scaled / y);
    }
    y * post_scale
}

/// Writes the $n \times n$ row-major combinatorial Laplacian $L = D - A$ into `out`.
///
/// Self-loops are ignored so row sums satisfy $\sum_{v} L_{uv} = 0$.
pub fn combinatorial_laplacian_dense(graph: &CsrGraph<'_>, out: &mut [f64]) -> CombResult<()> {
    let n = graph.num_vertices();
    let req = n.saturating_mul(n);
    if out.len() < req {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: req,
            actual: out.len(),
        });
    }
    out[..req].fill(0.0);
    let row_ptr = graph.row_ptr();
    let col_ind = graph.col_ind();
    for u in 0..n {
        let mut deg = 0usize;
        for &v in &col_ind[row_ptr[u]..row_ptr[u + 1]] {
            if u != v {
                out[mat_idx(u, v, n)] -= 1.0;
                deg += 1;
            }
        }
        out[mat_idx(u, u, n)] = deg as f64;
    }
    Ok(())
}

/// Writes the sparse CSR representation of $L = D - A$ (with sorted column indices per row)
/// into caller slices, returning `(num_vertices, nnz)`.
pub fn combinatorial_laplacian_csr(
    graph: &CsrGraph<'_>,
    row_ptr_out: &mut [usize],
    col_ind_out: &mut [usize],
    values_out: &mut [f64],
) -> CombResult<(usize, usize)> {
    let n = graph.num_vertices();
    let max_nnz = graph.nnz() + n;
    if row_ptr_out.len() < n + 1 || col_ind_out.len() < max_nnz || values_out.len() < max_nnz {
        return Err(CombinatoricsError::ScratchCapacityExceeded {
            required: (n + 1).max(max_nnz),
            available: row_ptr_out
                .len()
                .min(col_ind_out.len())
                .min(values_out.len()),
        });
    }
    let row_ptr = graph.row_ptr();
    let col_ind = graph.col_ind();
    let mut pos = 0usize;
    for u in 0..n {
        row_ptr_out[u] = pos;
        let nbrs = &col_ind[row_ptr[u]..row_ptr[u + 1]];
        let deg = nbrs.iter().filter(|&&v| v != u).count();
        let diag_pos = pos;
        col_ind_out[pos] = u;
        values_out[pos] = deg as f64;
        pos += 1;
        for &v in nbrs {
            if v != u {
                col_ind_out[pos] = v;
                values_out[pos] = -1.0;
                pos += 1;
            }
        }
        sort_csr_laplacian_row(
            &mut col_ind_out[diag_pos..pos],
            &mut values_out[diag_pos..pos],
        );
    }
    row_ptr_out[n] = pos;
    Ok((n, pos))
}

fn sort_csr_laplacian_row(cols: &mut [usize], vals: &mut [f64]) {
    for i in 1..cols.len() {
        let c = cols[i];
        let v = vals[i];
        let mut j = i;
        while j > 0 && cols[j - 1] > c {
            cols[j] = cols[j - 1];
            vals[j] = vals[j - 1];
            j -= 1;
        }
        cols[j] = c;
        vals[j] = v;
    }
}

/// Writes the $n \times n$ row-major symmetric normalized Laplacian
/// $\mathcal{L} = I - D^{-1/2} A D^{-1/2}$ into `out`.
///
/// Isolated vertices ($d_u = 0$) receive $\mathcal{L}_{uu} = 0$; non-isolated vertices receive $\mathcal{L}_{uu} = 1$.
pub fn normalized_laplacian_dense(
    graph: &CsrGraph<'_>,
    out: &mut [f64],
    inv_sqrt_deg_scratch: &mut [f64],
) -> CombResult<()> {
    let n = graph.num_vertices();
    let req = n.saturating_mul(n);
    if out.len() < req {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: req,
            actual: out.len(),
        });
    }
    if inv_sqrt_deg_scratch.len() < n {
        return Err(CombinatoricsError::ScratchCapacityExceeded {
            required: n,
            available: inv_sqrt_deg_scratch.len(),
        });
    }
    out[..req].fill(0.0);
    let row_ptr = graph.row_ptr();
    let col_ind = graph.col_ind();
    for (u, slot) in inv_sqrt_deg_scratch.iter_mut().take(n).enumerate() {
        let deg = col_ind[row_ptr[u]..row_ptr[u + 1]]
            .iter()
            .filter(|&&v| v != u)
            .count();
        *slot = if deg > 0 {
            1.0 / sqrt_f64(deg as f64)
        } else {
            0.0
        };
    }
    for u in 0..n {
        let du = inv_sqrt_deg_scratch[u];
        if du > 0.0 {
            out[mat_idx(u, u, n)] = 1.0;
            for &v in &col_ind[row_ptr[u]..row_ptr[u + 1]] {
                if u != v {
                    out[mat_idx(u, v, n)] -= du * inv_sqrt_deg_scratch[v];
                }
            }
        }
    }
    Ok(())
}
