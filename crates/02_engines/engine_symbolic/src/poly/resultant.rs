// [cite:engine_symbolic]
//! Sylvester resultant and polynomial discriminant over [`SolverWorkspace`].

use super::univariate::{poly_derivative_into, poly_effective_len};
use crate::error::SymbolicError;
use math_commons::math_kernel::types::flatten_2d_index;
use math_memory::{SolverWorkspace, padded_slice_bytes};
use math_scalars::RealField;

/// Computes a conservative workspace byte budget for [`poly_resultant`] and [`poly_discriminant`].
#[inline]
#[must_use]
pub const fn resultant_workspace_bytes<T: RealField>(max_len_a: usize, max_len_b: usize) -> usize {
    let dim = max_len_a.saturating_add(max_len_b).saturating_add(2);
    let Some(mat_bytes) = padded_slice_bytes::<T>(dim.saturating_mul(dim).saturating_add(dim))
    else {
        return usize::MAX;
    };
    mat_bytes.saturating_add(128)
}

/// Computes the univariate resultant $\operatorname{Res}(A, B)$ via partially pivoted Gaussian
/// elimination of the $(m + n) \times (m + n)$ Sylvester matrix inside `workspace`.
///
/// Mathematical form:
/// $$\operatorname{Res}(A, B) = \det S(A, B) = a_m^n b_n^m \prod_{i=1}^{m}\prod_{j=1}^{n}(\alpha_i - \beta_j)$$
///
/// Reference: `docs/math_specs/engine_symbolic.md`.
///
/// # Stability
/// Column partial pivoting bounds growth factors without suffering catastrophic cancellation
/// on near-singular intermediate remainder steps.
///
/// # Domain of Validity
/// Returns `0` if either polynomial is identically zero within `tol`; returns `1` when both
/// have degree `0`.
pub fn poly_resultant<T: RealField, W: SolverWorkspace + ?Sized>(
    a: &[T],
    b: &[T],
    tol: T,
    workspace: &mut W,
) -> Result<T, SymbolicError> {
    let len_a = poly_effective_len(a, tol);
    let len_b = poly_effective_len(b, tol);
    if len_a == 0 || len_b == 0 {
        return Ok(T::ZERO);
    }
    let m = len_a - 1;
    let n = len_b - 1;
    if m == 0 && n == 0 {
        return Ok(T::ONE);
    }
    if m == 0 {
        return Ok(a[0].powi(n as i32));
    }
    if n == 0 {
        return Ok(b[0].powi(m as i32));
    }

    let dim = m + n;
    let mat = workspace.alloc_slice::<T>(dim * dim)?;
    mat.fill(T::ZERO);

    for row in 0..n {
        for j in 0..=m {
            mat[flatten_2d_index(row, row + j, dim)] = a[m - j];
        }
    }
    for row in 0..m {
        let r = n + row;
        for j in 0..=n {
            mat[flatten_2d_index(r, row + j, dim)] = b[n - j];
        }
    }

    sylvester_determinant_in_place(mat, dim, tol)
}

/// Computes the polynomial discriminant:
/// $$\operatorname{Disc}(A) = \frac{(-1)^{d(d-1)/2}}{a_d}\,\operatorname{Res}(A, A').$$
pub fn poly_discriminant<T: RealField, W: SolverWorkspace + ?Sized>(
    coeffs: &[T],
    tol: T,
    workspace: &mut W,
) -> Result<T, SymbolicError> {
    let eff = poly_effective_len(coeffs, tol);
    if eff <= 1 {
        return Err(SymbolicError::DimensionMismatch {
            expected: 2,
            actual: eff,
        });
    }
    let d = eff - 1;
    let lead = coeffs[d];
    let mut cursor = workspace.cursor();
    let deriv = cursor.alloc_slice::<T>(d)?;
    let mut sub_ws = cursor.into_arena();
    let nd = poly_derivative_into(&coeffs[..eff], deriv, tol)?;
    let res = poly_resultant(&coeffs[..eff], &deriv[..nd], tol, &mut sub_ws)?;
    let sign = if ((d * (d - 1)) / 2) % 2 == 1 {
        -T::ONE
    } else {
        T::ONE
    };
    Ok(sign * res / lead)
}

fn sylvester_determinant_in_place<T: RealField>(
    mat: &mut [T],
    dim: usize,
    tol: T,
) -> Result<T, SymbolicError> {
    let mut max_entry = T::ZERO;
    for &v in mat.iter() {
        max_entry = max_entry.max(v.abs());
    }
    if max_entry <= tol {
        return Ok(T::ZERO);
    }
    let pivot_tol = tol.max(T::EPSILON * T::from_usize(dim * 4) * max_entry);
    let mut sign = T::ONE;
    let mut det = T::ONE;

    let mut col_major = math_scalars::MatrixViewMut::new(mat, dim, dim);
    for col in 0..dim {
        let mut pivot_row = col;
        let mut pivot_abs = col_major[math_scalars::RowCol::new(col, col)].abs();
        for r in (col + 1)..dim {
            let cand = col_major[math_scalars::RowCol::new(col, r)].abs();
            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = r;
            }
        }
        if pivot_abs <= pivot_tol {
            return Ok(T::ZERO);
        }
        if pivot_row != col {
            for c in col..dim {
                col_major.swap(
                    math_scalars::RowCol::new(c, col),
                    math_scalars::RowCol::new(c, pivot_row),
                );
            }
            sign = -sign;
        }
        let pivot = col_major[math_scalars::RowCol::new(col, col)];
        det *= pivot;
        for r in (col + 1)..dim {
            let factor = col_major[math_scalars::RowCol::new(col, r)] / pivot;
            if factor != T::ZERO {
                for c in (col + 1)..dim {
                    let sub = factor * col_major[math_scalars::RowCol::new(c, col)];
                    col_major[math_scalars::RowCol::new(c, r)] -= sub;
                }
            }
        }
    }
    Ok(sign * det)
}
