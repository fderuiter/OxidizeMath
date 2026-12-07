use crate::error::EpidemiologyError;
use engine_linalg::scalar::Complex;
use engine_linalg::{
    LinalgError, LinalgWorkspace, lu_inverse, lu_inverse_workspace_len, mat_idx, mat_mul,
    real_eigenvalues_francis, real_eigenvalues_workspace_len,
};
use nalgebra::DMatrix;

fn validate_flat_r0_inputs(
    n: usize,
    f_flat: &[f64],
    v_flat: &[f64],
) -> Result<usize, EpidemiologyError> {
    if n == 0 {
        return Err(EpidemiologyError::Math(
            math_commons::error::MathError::DimensionMismatch {
                expected: math_commons::math_kernel::types::Dimension(1),
                actual: math_commons::math_kernel::types::Dimension(0),
            },
        ));
    }
    let expected_len = n.checked_mul(n).ok_or(EpidemiologyError::Math(
        math_commons::error::MathError::DimensionMismatch {
            expected: math_commons::math_kernel::types::Dimension(n),
            actual: math_commons::math_kernel::types::Dimension(f_flat.len()),
        },
    ))?;
    if f_flat.len() != expected_len || v_flat.len() != expected_len {
        return Err(EpidemiologyError::Math(
            math_commons::error::MathError::DimensionMismatch {
                expected: math_commons::math_kernel::types::Dimension(expected_len),
                actual: math_commons::math_kernel::types::Dimension(f_flat.len().min(v_flat.len())),
            },
        ));
    }
    if !f_flat.iter().all(|v| v.is_finite()) || !v_flat.iter().all(|v| v.is_finite()) {
        return Err(EpidemiologyError::InvalidParameter {
            name: "f_or_v_matrix".to_string(),
            value: f64::NAN,
        });
    }
    Ok(expected_len)
}

/// Calculates the Spectral Radius ($R_0 = \rho(F V^{-1})$) from Transmission ($F$) and Transition ($V$) matrices
/// using `#![no_std]` [`engine_linalg`] LU inversion and Francis double-shift QR eigenvalues.
///
/// # Returns
/// * `Ok(f64)`: The spectral radius ($R_0$).
/// * `Err(EpidemiologyError)`: `EpidemiologyError::Math` if dimensions mismatch or `EpidemiologyError::SingularTransitionMatrix` if $V$ is singular.
#[verified_engine::verified(alloc_ok = "eigenvalue_solver")]
pub fn calculate_r0_matrix(
    f_mat: &DMatrix<f64>,
    v_mat: &DMatrix<f64>,
) -> Result<f64, EpidemiologyError> {
    if f_mat.nrows() == 0
        || f_mat.nrows() != f_mat.ncols()
        || f_mat.nrows() != v_mat.nrows()
        || f_mat.ncols() != v_mat.ncols()
    {
        return Err(EpidemiologyError::Math(
            math_commons::error::MathError::DimensionMismatch {
                expected: math_commons::math_kernel::types::Dimension(f_mat.nrows()),
                actual: math_commons::math_kernel::types::Dimension(v_mat.ncols()),
            },
        ));
    }
    let n = f_mat.nrows();
    let mut f_flat = vec![0.0_f64; n * n];
    let mut v_flat = vec![0.0_f64; n * n];
    for r in 0..n {
        for c in 0..n {
            f_flat[mat_idx(r, c, n)] = f_mat[(r, c)];
            v_flat[mat_idx(r, c, n)] = v_mat[(r, c)];
        }
    }
    calculate_r0_from_flat_matrices(n, &f_flat, &v_flat)
}

/// Computes the next-generation spectral radius $R_0 = \rho(F V^{-1})$ from row-major `n * n` slices.
#[verified_engine::verified(alloc_ok = "eigenvalue_solver")]
pub fn calculate_r0_from_flat_matrices(
    n: usize,
    f_flat: &[f64],
    v_flat: &[f64],
) -> Result<f64, EpidemiologyError> {
    let len = validate_flat_r0_inputs(n, f_flat, v_flat)?;
    let mut v_inv = vec![0.0_f64; len];
    let mut pivots = vec![0_usize; n];
    let mut inv_scratch = vec![0.0_f64; lu_inverse_workspace_len(n)];
    let mut inv_ws = LinalgWorkspace::new(&mut inv_scratch);
    lu_inverse(v_flat, &mut v_inv, n, &mut pivots, &mut inv_ws).map_err(|err| match err {
        LinalgError::SingularMatrix => EpidemiologyError::SingularTransitionMatrix,
        _ => EpidemiologyError::InvalidParameter {
            name: "f_or_v_matrix".to_string(),
            value: f64::NAN,
        },
    })?;

    let mut k_flat = vec![0.0_f64; len];
    mat_mul(f_flat, n, n, &v_inv, n, &mut k_flat)
        .map_err(|_| EpidemiologyError::SingularTransitionMatrix)?;

    let mut eigvals = vec![Complex::new(0.0_f64, 0.0); n];
    let mut eig_scratch = vec![0.0_f64; real_eigenvalues_workspace_len(n)];
    let mut eig_ws = LinalgWorkspace::new(&mut eig_scratch);
    real_eigenvalues_francis(&k_flat, n, &mut eigvals, &mut eig_ws)
        .map_err(|_| EpidemiologyError::ConvergenceFailure { iterations: 60 * n })?;

    Ok(eigvals.iter().map(|c| c.norm()).fold(0.0_f64, f64::max))
}

#[cfg(test)]
mod tests {
    use super::super::compartmental;
    use super::*;

    #[test]
    #[verified_engine::verified]
    fn test_matrix_r0_scalar_equivalence() {
        let beta = 2.0;
        let gamma = 1.0;
        let f = DMatrix::from_vec(1, 1, vec![beta]);
        let v = DMatrix::from_vec(1, 1, vec![gamma]);
        let r0_matrix = calculate_r0_matrix(&f, &v).unwrap();
        let r0_scalar = compartmental::basic_reproduction_number(beta, gamma);
        assert!((r0_matrix - r0_scalar).abs() < math_commons::registry::TOLERANCE_FAST);
    }

    #[test]
    #[verified_engine::verified]
    fn test_seir_2x2_and_singular_transition_matrix() {
        // SEIR: E -> I at rate sigma = 0.5, I removed at gamma = 0.25, transmission beta = 0.75 => R0 = beta / gamma = 3.0
        let f_flat = [0.0, 0.75, 0.0, 0.0];
        let v_flat = [0.5, 0.0, -0.5, 0.25];
        let r0 = calculate_r0_from_flat_matrices(2, &f_flat, &v_flat).unwrap();
        assert!((r0 - 3.0).abs() < 1.0e-12);

        let singular_v = [0.5, 0.0, 0.5, 0.0];
        assert_eq!(
            calculate_r0_from_flat_matrices(2, &f_flat, &singular_v),
            Err(EpidemiologyError::SingularTransitionMatrix)
        );
    }
}
