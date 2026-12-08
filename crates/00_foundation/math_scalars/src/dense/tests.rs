use super::*;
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
