use super::*;
use crate::LinalgError;
use alloc::vec;

#[test]
fn test_dense_vector_ops() {
    let a = DenseVector::from_vec(vec![3.0_f64, 4.0]);
    let b = DenseVector::from_slice(&[1.0_f64, 2.0]);
    assert!((a.norm() - 5.0).abs() < 1e-12);
    assert!((a.dot(&b) - 11.0).abs() < 1e-12);
    assert_eq!((&a + &b).as_slice(), &[4.0, 6.0]);
    assert_eq!((&a - &b).as_slice(), &[2.0, 2.0]);
    assert_eq!((&a * 2.0).as_slice(), &[6.0, 8.0]);
    assert!((a.normalize().norm() - 1.0).abs() < 1e-12);
}

#[test]
fn test_dense_matrix_layout_and_mul() {
    let a = DenseMatrix::from_row_slice(2, 3, &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = DenseMatrix::from_row_slice(3, 2, &[7.0_f64, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let c = a.try_mul(&b).expect("valid mul");
    assert_eq!(c.shape(), (2, 2));
    assert_eq!(c[(0, 0)], 58.0);
    assert_eq!(c[(0, 1)], 64.0);
    assert_eq!(c[(1, 0)], 139.0);
    assert_eq!(c[(1, 1)], 154.0);

    let at = a.transpose();
    assert_eq!(at.shape(), (3, 2));
    assert_eq!(at[(2, 0)], 3.0);
    assert_eq!(at[(1, 1)], 5.0);

    let x = DenseVector::from_slice(&[1.0_f64, 0.0, 2.0]);
    let y = a.try_mat_vec(&x).expect("valid mat-vec");
    assert_eq!(y.as_slice(), &[7.0, 16.0]);
}

#[test]
fn test_dense_matrix_column_slice_conversion() {
    // Column-major [1, 3, 2, 4] for 2x2 is [[1, 2], [3, 4]]
    let m = DenseMatrix::try_from_column_slice(2, 2, &[1.0_f64, 3.0, 2.0, 4.0]).expect("col slice");
    assert_eq!(m[(0, 0)], 1.0);
    assert_eq!(m[(0, 1)], 2.0);
    assert_eq!(m[(1, 0)], 3.0);
    assert_eq!(m[(1, 1)], 4.0);
    assert_eq!(m.trace(), 5.0);
}

#[cfg(feature = "serde")]
#[test]
fn test_dense_serde_roundtrip() {
    let m = DenseMatrix::from_row_slice(2, 2, &[1.0_f64, 2.0, 3.0, 4.0]);
    let v = DenseVector::from_slice(&[5.0_f64, 6.0]);
    let m2: DenseMatrix<f64> = serde_json::from_str(&serde_json::to_string(&m).unwrap()).unwrap();
    let v2: DenseVector<f64> = serde_json::from_str(&serde_json::to_string(&v).unwrap()).unwrap();
    assert_eq!(m, m2);
    assert_eq!(v, v2);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn test_dense_matrix_index_oob_col_panics() {
    let m = DenseMatrix::from_row_slice(2, 2, &[1.0_f64, 2.0, 3.0, 4.0]);
    let _ = m[(0, 2)];
}

#[test]
#[should_panic(expected = "out of bounds")]
fn test_dense_matrix_index_mut_oob_col_panics() {
    let mut m = DenseMatrix::from_row_slice(2, 2, &[1.0_f64, 2.0, 3.0, 4.0]);
    m[(0, 2)] = 9.0;
}

#[test]
#[should_panic(expected = "length mismatch")]
fn test_dense_matrix_from_row_slice_mismatch_panics() {
    let _ = DenseMatrix::from_row_slice(2, 2, &[1.0_f64, 2.0, 3.0]);
}

#[test]
#[should_panic(expected = "length mismatch")]
fn test_dense_matrix_from_column_slice_mismatch_panics() {
    let _ = DenseMatrix::from_column_slice(2, 2, &[1.0_f64, 2.0, 3.0]);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn test_dense_matrix_column_vec_oob_panics() {
    let m = DenseMatrix::from_row_slice(2, 2, &[1.0_f64, 2.0, 3.0, 4.0]);
    let _ = m.column_vec(2);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn test_dense_matrix_row_vec_oob_panics() {
    let m = DenseMatrix::from_row_slice(2, 2, &[1.0_f64, 2.0, 3.0, 4.0]);
    let _ = m.row_vec(2);
}

#[test]
fn test_dense_matrix_column_clamping_and_empty() {
    let m = DenseMatrix::from_row_slice(2, 2, &[1.0_f64, 2.0, 3.0, 4.0]);
    assert_eq!(m.column(0).as_slice(), &[1.0, 3.0]);
    assert_eq!(m.column(5).as_slice(), &[2.0, 4.0]);

    let empty = DenseMatrix::<f64>::zeros(3, 0);
    assert!(empty.column(0).is_empty());
}

#[test]
#[should_panic(expected = "shape mismatch")]
fn test_dense_matrix_add_shape_mismatch_panics() {
    let a = DenseMatrix::from_row_slice(2, 3, &[1.0_f64; 6]);
    let b = DenseMatrix::from_row_slice(3, 2, &[1.0_f64; 6]);
    let _ = &a + &b;
}

#[test]
#[should_panic(expected = "shape mismatch")]
fn test_dense_matrix_sub_shape_mismatch_panics() {
    let a = DenseMatrix::from_row_slice(2, 3, &[1.0_f64; 6]);
    let b = DenseMatrix::from_row_slice(3, 2, &[1.0_f64; 6]);
    let _ = &a - &b;
}

#[test]
#[should_panic(expected = "shape mismatch")]
fn test_dense_matrix_add_assign_shape_mismatch_panics() {
    let mut a = DenseMatrix::from_row_slice(2, 2, &[1.0_f64; 4]);
    let b = DenseMatrix::from_row_slice(2, 3, &[1.0_f64; 6]);
    a += &b;
}

#[test]
#[should_panic(expected = "shape mismatch")]
fn test_dense_matrix_sub_assign_shape_mismatch_panics() {
    let mut a = DenseMatrix::from_row_slice(2, 2, &[1.0_f64; 4]);
    let b = DenseMatrix::from_row_slice(2, 3, &[1.0_f64; 6]);
    a -= &b;
}

#[test]
#[should_panic(expected = "dimension mismatch")]
fn test_dense_matrix_mul_mismatch_panics() {
    let a = DenseMatrix::from_row_slice(2, 3, &[1.0_f64; 6]);
    let b = DenseMatrix::from_row_slice(2, 2, &[1.0_f64; 4]);
    let _ = &a * &b;
}

#[test]
#[should_panic(expected = "dimension mismatch")]
fn test_dense_matrix_mat_vec_mismatch_panics() {
    let a = DenseMatrix::from_row_slice(2, 3, &[1.0_f64; 6]);
    let v = DenseVector::from_slice(&[1.0_f64, 2.0]);
    let _ = &a * &v;
}

#[test]
#[should_panic(expected = "mismatch")]
fn test_dense_matrix_mul_to_mismatch_panics() {
    let a = DenseMatrix::from_row_slice(2, 3, &[1.0_f64; 6]);
    let x = DenseVector::from_slice(&[1.0_f64, 2.0, 3.0]);
    let mut out = DenseVector::zeros(3);
    a.mul_to(&x, &mut out);
}

#[test]
#[should_panic(expected = "shape mismatch")]
fn test_dense_matrix_component_mul_mismatch_panics() {
    let a = DenseMatrix::from_row_slice(2, 2, &[1.0_f64; 4]);
    let b = DenseMatrix::from_row_slice(2, 3, &[1.0_f64; 6]);
    let _ = a.component_mul(&b);
}

#[test]
#[should_panic(expected = "dimension mismatch")]
fn test_dense_vector_dot_mismatch_panics() {
    let a = DenseVector::from_slice(&[1.0_f64, 2.0]);
    let b = DenseVector::from_slice(&[1.0_f64, 2.0, 3.0]);
    let _ = a.dot(&b);
}

#[test]
#[should_panic(expected = "dimension mismatch")]
fn test_dense_vector_component_mul_mismatch_panics() {
    let a = DenseVector::from_slice(&[1.0_f64, 2.0]);
    let b = DenseVector::from_slice(&[1.0_f64, 2.0, 3.0]);
    let _ = a.component_mul(&b);
}

#[test]
#[should_panic(expected = "length mismatch")]
fn test_dense_vector_add_mismatch_panics() {
    let a = DenseVector::from_slice(&[1.0_f64, 2.0]);
    let b = DenseVector::from_slice(&[1.0_f64, 2.0, 3.0]);
    let _ = &a + &b;
}

#[test]
#[should_panic(expected = "length mismatch")]
fn test_dense_vector_sub_assign_mismatch_panics() {
    let mut a = DenseVector::from_slice(&[1.0_f64, 2.0]);
    let b = DenseVector::from_slice(&[1.0_f64, 2.0, 3.0]);
    a -= &b;
}

#[cfg(feature = "serde")]
#[test]
fn test_dense_matrix_serde_rejects_invalid_payloads() {
    let mismatched = r#"{"data":[1.0,2.0,3.0],"nrows":2,"ncols":2}"#;
    assert!(serde_json::from_str::<DenseMatrix<f64>>(mismatched).is_err());

    let overflow = alloc::format!(r#"{{"data":[],"nrows":{},"ncols":2}}"#, usize::MAX);
    assert!(serde_json::from_str::<DenseMatrix<f64>>(&overflow).is_err());
}

#[test]
fn test_dense_try_companions_ok_and_err() {
    let a = DenseMatrix::from_row_slice(2, 3, &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = DenseMatrix::from_row_slice(2, 3, &[2.0_f64, 3.0, 4.0, 5.0, 6.0, 7.0]);
    let wrong = DenseMatrix::from_row_slice(2, 2, &[1.0_f64; 4]);

    assert_eq!(a.try_column_vec(1).unwrap().as_slice(), &[2.0, 5.0]);
    assert_eq!(a.try_column_vec(3), Err(LinalgError::DimensionMismatch));

    assert_eq!(a.try_row_vec(1).unwrap().as_slice(), &[4.0, 5.0, 6.0]);
    assert_eq!(a.try_row_vec(2), Err(LinalgError::DimensionMismatch));

    let hadamard = a.try_component_mul(&b).unwrap();
    assert_eq!(hadamard.as_slice(), &[2.0, 6.0, 12.0, 20.0, 30.0, 42.0]);
    assert_eq!(
        a.try_component_mul(&wrong),
        Err(LinalgError::DimensionMismatch)
    );

    let x = DenseVector::from_slice(&[1.0_f64, 2.0, 3.0]);
    let mut out = DenseVector::zeros(2);
    a.try_mul_to(&x, &mut out).unwrap();
    assert_eq!(out.as_slice(), &[14.0, 32.0]);
    let mut bad_out = DenseVector::zeros(3);
    assert_eq!(
        a.try_mul_to(&x, &mut bad_out),
        Err(LinalgError::DimensionMismatch)
    );

    let v1 = DenseVector::from_slice(&[2.0_f64, 4.0]);
    let v2 = DenseVector::from_slice(&[3.0_f64, 5.0]);
    assert_eq!(v1.try_component_mul(&v2).unwrap().as_slice(), &[6.0, 20.0]);
    assert_eq!(
        v1.try_component_mul(&x),
        Err(LinalgError::DimensionMismatch)
    );
}

#[test]
fn test_dense_matrix_complex_norm_squared_and_scaled_norm() {
    use crate::Complex;

    let c = DenseMatrix::from_row_slice(
        2,
        2,
        &[
            Complex::new(1.0_f64, 0.0),
            Complex::new(0.0, 1.0),
            Complex::new(0.0, 0.0),
            Complex::new(0.0, 0.0),
        ],
    );
    assert!((c.norm_squared() - 2.0).abs() < 1e-12);
    assert!((c.norm() - core::f64::consts::SQRT_2).abs() < 1e-12);

    let c_huge = DenseMatrix::from_row_slice(1, 1, &[Complex::new(3.0e200_f64, 4.0e200)]);
    assert!((c_huge.norm() - 5.0e200).abs() / 5.0e200 < 1e-12);

    let huge_f64 = DenseMatrix::from_row_slice(1, 2, &[3.0e200_f64, 4.0e200]);
    assert!((huge_f64.norm() - 5.0e200).abs() / 5.0e200 < 1e-12);
    let tiny_f64 = DenseMatrix::from_row_slice(1, 2, &[3.0e-200_f64, 4.0e-200]);
    assert!((tiny_f64.norm() - 5.0e-200).abs() / 5.0e-200 < 1e-12);

    let huge_f32 = DenseMatrix::from_row_slice(1, 2, &[3.0e30_f32, 4.0e30]);
    assert!((huge_f32.norm() - 5.0e30_f32).abs() / 5.0e30_f32 < 1e-6);
    let tiny_f32 = DenseMatrix::from_row_slice(1, 2, &[3.0e-30_f32, 4.0e-30]);
    assert!((tiny_f32.norm() - 5.0e-30_f32).abs() / 5.0e-30_f32 < 1e-6);

    assert_eq!(DenseMatrix::<f64>::zeros(0, 0).norm(), 0.0);
    assert_eq!(DenseMatrix::<f64>::zeros(2, 2).norm(), 0.0);
    assert!(
        DenseMatrix::from_row_slice(1, 2, &[f64::NAN, 1.0])
            .norm()
            .is_nan()
    );
    assert!(
        DenseMatrix::from_row_slice(1, 2, &[f64::INFINITY, f64::NAN])
            .norm()
            .is_nan()
    );
    assert!(
        DenseMatrix::from_row_slice(1, 2, &[f64::INFINITY, 1.0])
            .norm()
            .is_infinite()
    );
    assert!(
        DenseMatrix::from_row_slice(1, 2, &[f64::NEG_INFINITY, 0.0])
            .norm()
            .is_infinite()
    );
}

#[test]
fn test_dense_matrix_try_exp_hardening() {
    assert_eq!(
        DenseMatrix::<f64>::zeros(0, 0).try_exp(),
        Ok(DenseMatrix::zeros(0, 0))
    );
    assert_eq!(
        DenseMatrix::<f64>::zeros(2, 3).try_exp(),
        Err(LinalgError::DimensionMismatch)
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let m = DenseMatrix::from_row_slice(1, 1, &[bad]);
        assert_eq!(m.try_exp(), Err(LinalgError::InvalidInput));
    }

    let diag = DenseMatrix::from_diagonal(&DenseVector::from_slice(&[1.0_f64, -1.0]));
    let exp_diag = diag.try_exp().expect("diag exp");
    assert!((exp_diag[(0, 0)] - core::f64::consts::E).abs() < 1e-12);
    assert!((exp_diag[(1, 1)] - (-1.0_f64).exp()).abs() < 1e-12);

    // Large positive diagonal overflows cleanly with NonConvergence instead of Ok(Inf/NaN).
    let huge_pos = DenseMatrix::from_diagonal(&DenseVector::from_slice(&[1.0e20_f64, 1.0e20]));
    assert_eq!(huge_pos.try_exp(), Err(LinalgError::NonConvergence));

    // Large negative diagonal exceeds 2^60 norm threshold and decays cleanly to zero.
    let huge_neg = DenseMatrix::from_diagonal(&DenseVector::from_slice(&[-1.0e20_f64, -1.0e20]));
    let exp_neg = huge_neg.try_exp().expect("large negative diag exp");
    assert!(
        exp_neg
            .as_slice()
            .iter()
            .all(|v| v.is_finite() && *v == 0.0)
    );

    // Large-norm f32 matrix also avoids norm overflow and reports NonConvergence on overflow.
    let huge_f32 = DenseMatrix::from_diagonal(&DenseVector::from_slice(&[1.0e25_f32, 1.0e25]));
    assert_eq!(huge_f32.try_exp(), Err(LinalgError::NonConvergence));
}

#[test]
fn test_dense_matrix_solve_linear_and_try_inverse_scales_f64() {
    for scale in [1.0e-200_f64, 1.0e-16, 1.0e100, 1.0e200] {
        let a = DenseMatrix::from_row_slice(
            2,
            2,
            &[4.0 * scale, 7.0 * scale, 2.0 * scale, 6.0 * scale],
        );
        let inv = a.try_inverse().expect("scaled f64 matrix invertible");
        let id = &a * &inv;
        assert!((id[(0, 0)] - 1.0).abs() < 1e-12);
        assert!(id[(0, 1)].abs() < 1e-12);
        assert!(id[(1, 0)].abs() < 1e-12);
        assert!((id[(1, 1)] - 1.0).abs() < 1e-12);

        let x_true = DenseVector::from_slice(&[1.5_f64, -2.5]);
        let b = &a * &x_true;
        let x = a.solve_linear(&b).expect("scaled f64 linear solve");
        assert!((x[0] - x_true[0]).abs() < 1e-12);
        assert!((x[1] - x_true[1]).abs() < 1e-12);
    }

    // Zero rhs with invertible vs singular matrix.
    let id = DenseMatrix::identity(2, 2);
    let zero_rhs = DenseVector::zeros(2);
    assert_eq!(id.solve_linear(&zero_rhs).unwrap().as_slice(), &[0.0, 0.0]);
    let singular = DenseMatrix::from_row_slice(2, 2, &[1.0_f64, 2.0, 2.0, 4.0]);
    assert!(singular.solve_linear(&zero_rhs).is_none());
    assert!(singular.try_inverse().is_none());
}

#[test]
fn test_dense_matrix_solve_linear_and_try_inverse_f32_and_rejections() {
    for scale in [1.0e-30_f32, 1.0e-16, 1.0e20, 1.0e30] {
        let a = DenseMatrix::from_diagonal(&DenseVector::from_slice(&[scale, 2.0 * scale]));
        let inv = a.try_inverse().expect("scaled f32 matrix invertible");
        assert!((inv[(0, 0)] * scale - 1.0).abs() < 1e-5);
        assert!((inv[(1, 1)] * (2.0 * scale) - 1.0).abs() < 1e-5);

        let b = DenseVector::from_slice(&[3.0 * scale, -4.0 * scale]);
        let x = a.solve_linear(&b).expect("scaled f32 linear solve");
        assert!((x[0] - 3.0).abs() < 1e-5);
        assert!((x[1] + 2.0).abs() < 1e-5);
    }

    // Numerically singular f32 matrix (with rounding error ~1e-7) must be rejected.
    let singular_f32 = DenseMatrix::from_row_slice(2, 2, &[1.0_f32, 1.0 / 3.0, 3.0, 1.0]);
    assert!(singular_f32.try_inverse().is_none());

    // Non-finite inputs and overflowing outputs must return None.
    let id = DenseMatrix::identity(2, 2);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            DenseMatrix::from_diagonal(&DenseVector::from_slice(&[bad, 1.0]))
                .try_inverse()
                .is_none()
        );
        assert!(
            id.solve_linear(&DenseVector::from_slice(&[bad, 1.0]))
                .is_none()
        );
    }
    assert!(DenseMatrix::<f64>::zeros(2, 2).try_inverse().is_none());
    assert!(DenseMatrix::<f64>::zeros(0, 0).try_inverse().is_none());

    // Subnormal diagonal whose inverse overflows f64::MAX must return None.
    let subnormal = DenseMatrix::from_diagonal(&DenseVector::from_slice(&[1.0e-310_f64, 1.0e-310]));
    assert!(subnormal.try_inverse().is_none());

    // Overflowing solution vector (1e200 / 1e-200 = inf) must return None.
    let tiny = DenseMatrix::from_diagonal(&DenseVector::from_slice(&[1.0e-200_f64, 1.0e-200]));
    let huge_rhs = DenseVector::from_slice(&[1.0e200_f64, 1.0e200]);
    assert!(tiny.solve_linear(&huge_rhs).is_none());
}
