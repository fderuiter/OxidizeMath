//! `#![no_std]` + `alloc` linear dynamical stability and natural-frequency analyzers over
//! `nalgebra::DMatrix<f64>` backed by [`crate::real_eigenvalues_francis`].
// [cite:engine_linalg]
// [cite:advanced_linear_algebra]

use alloc::vec;
use alloc::vec::Vec;
use nalgebra::DMatrix;

use crate::scalar::{Complex, ComplexField};
use crate::schur::{real_eigenvalues_francis, real_eigenvalues_workspace_len};
use crate::types::{LinalgError, LinalgWorkspace, mat_idx};

const IMAG_REAL_TOL: f64 = 1.0e-12;

fn copy_dmatrix_row_major(matrix: &DMatrix<f64>) -> Result<(usize, Vec<f64>), LinalgError> {
    let (nrows, ncols) = matrix.shape();
    if nrows != ncols {
        return Err(LinalgError::DimensionMismatch);
    }
    let mut flat = vec![0.0_f64; nrows * ncols];
    for r in 0..nrows {
        for c in 0..ncols {
            flat[mat_idx(r, c, ncols)] = matrix[(r, c)];
        }
    }
    Ok((nrows, flat))
}

/// Fallibly computes all complex eigenvalues of a square `DMatrix<f64>` via [`real_eigenvalues_francis`].
pub fn try_matrix_eigenvalues(matrix: &DMatrix<f64>) -> Result<Vec<Complex<f64>>, LinalgError> {
    let (n, flat) = copy_dmatrix_row_major(matrix)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut eigvals = vec![Complex::new(0.0, 0.0); n];
    let mut scratch = vec![0.0_f64; real_eigenvalues_workspace_len(n)];
    let mut ws = LinalgWorkspace::new(&mut scratch);
    real_eigenvalues_francis(&flat, n, &mut eigvals, &mut ws)?;
    Ok(eigvals)
}

/// Fallible companion to [`is_stable`]: returns `Ok(true)` iff $A$ is square and every eigenvalue
/// satisfies $\Re(\lambda_i) < 0$.
pub fn try_is_stable(matrix: &DMatrix<f64>) -> Result<bool, LinalgError> {
    let eigens = try_matrix_eigenvalues(matrix)?;
    if eigens.is_empty() {
        return Ok(true);
    }
    Ok(eigens.iter().all(|lambda| lambda.re < 0.0))
}

/// Checks whether a linear dynamical system $\dot{u} = A u$ represented by square `matrix` $A$
/// is asymptotically Hurwitz-stable ($\Re(\lambda_i) < 0$ for every eigenvalue $\lambda_i$).
///
/// ## Mathematical Formulation
/// Evaluates the spectrum $\sigma(A) \subset \mathbb{C}$ via [`real_eigenvalues_francis`] and
/// verifies $\max_{\lambda \in \sigma(A)} \Re(\lambda) < 0$.
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(n^3)$ Francis double-shift QR iterations.
/// - **Space**: $\mathcal{O}(n^2)$ temporary scratch buffer.
///
/// ## Error Bounds & Conditioning
/// Returns `false` if `matrix` is non-square, non-finite, or fails to converge.
///
/// # Examples
/// ```rust
/// use engine_linalg::nalgebra_ops::eigen::is_stable;
/// use nalgebra::DMatrix;
///
/// let stable = DMatrix::from_row_slice(2, 2, &[-2.0, 0.0, 0.0, -3.0]);
/// assert!(is_stable(&stable));
///
/// let unstable = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, -3.0]);
/// assert!(!is_stable(&unstable));
/// ```
#[must_use]
pub fn is_stable(matrix: &DMatrix<f64>) -> bool {
    try_is_stable(matrix).unwrap_or(false)
}

/// Fallible companion to [`natural_frequencies`] for second-order oscillatory systems $\ddot{x} = A x$.
pub fn try_natural_frequencies(matrix: &DMatrix<f64>) -> Result<Vec<f64>, LinalgError> {
    let eigens = try_matrix_eigenvalues(matrix)?;
    let mut freqs = Vec::with_capacity(eigens.len());
    for lambda in eigens {
        let neg_re = -lambda.re;
        let neg_im = -lambda.im;
        if neg_im.abs() < IMAG_REAL_TOL && neg_re >= 0.0 {
            freqs.push(<f64 as ComplexField>::sqrt(neg_re));
        } else {
            freqs.push(f64::NAN);
        }
    }
    Ok(freqs)
}

/// Calculates the natural oscillation frequencies $\omega_i = \sqrt{-\lambda_i}$ of $\ddot{x} = A x$.
///
/// Modes whose negated eigenvalue $-\lambda_i$ has non-negligible imaginary part or negative real part
/// (unstable/non-oscillatory modes) yield `f64::NAN`.
///
/// # Examples
/// ```rust
/// use engine_linalg::nalgebra_ops::eigen::natural_frequencies;
/// use nalgebra::DMatrix;
///
/// let matrix = DMatrix::from_row_slice(2, 2, &[-4.0, 0.0, 0.0, -9.0]);
/// let freqs = natural_frequencies(&matrix);
/// assert!(freqs.iter().any(|&f| (f - 2.0).abs() < 1.0e-5));
/// assert!(freqs.iter().any(|&f| (f - 3.0).abs() < 1.0e-5));
/// ```
#[must_use]
pub fn natural_frequencies(matrix: &DMatrix<f64>) -> Vec<f64> {
    try_natural_frequencies(matrix).unwrap_or_default()
}
