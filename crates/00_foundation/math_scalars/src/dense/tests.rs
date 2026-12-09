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
