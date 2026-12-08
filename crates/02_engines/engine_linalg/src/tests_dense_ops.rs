#[cfg(feature = "alloc")]
mod dense_solver_tests {
    use crate::dense_ops::{
        cholesky_factor_dense, cholesky_solve_dense, least_squares_dense, lu_determinant_dense,
        lu_inverse_dense, pseudoinverse_dense, real_eigenvalues_dense, solve_linear_system_dense,
        svd_dense, symmetric_eigen_dense, tikhonov_solve_dense,
    };
    use crate::{DenseMatrix, DenseVector, DenseView, LinalgError};

    #[test]
    fn test_dense_lu_cholesky_and_view() {
        let a = DenseMatrix::from_row_slice(2, 2, &[4.0_f64, 2.0, 2.0, 5.0]);
        let b = DenseVector::from_slice(&[6.0_f64, 7.0]);
        let view = DenseView::from_matrix(&a);
        assert_eq!(view.get(0, 1), 2.0);

        let x_lu = solve_linear_system_dense(&a, &b).expect("LU solve");
        let x_chol = cholesky_solve_dense(&a, &b).expect("Cholesky solve");
        assert!((x_lu[0] - 1.0).abs() < 1e-12 && (x_lu[1] - 1.0).abs() < 1e-12);
        assert!((x_chol[0] - 1.0).abs() < 1e-12 && (x_chol[1] - 1.0).abs() < 1e-12);

        let l = cholesky_factor_dense(&a).expect("Cholesky factor");
        let recon = &l * &l.transpose();
        assert!((recon[(0, 0)] - 4.0).abs() < 1e-12);
        assert!((recon[(1, 1)] - 5.0).abs() < 1e-12);

        let det = lu_determinant_dense(&a).expect("det");
        assert!((det - 16.0).abs() < 1e-12);
        let inv = lu_inverse_dense(&a).expect("inv");
        let id = &a * &inv;
        assert!((id[(0, 0)] - 1.0).abs() < 1e-12 && id[(0, 1)].abs() < 1e-12);
    }

    #[test]
    fn test_dense_eigen_svd_and_least_squares() {
        let sym = DenseMatrix::from_row_slice(2, 2, &[2.0_f64, 1.0, 1.0, 2.0]);
        let (evals, evecs) = symmetric_eigen_dense(&sym).expect("sym eigen");
        let mut sorted = evals.into_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        assert!((sorted[0] - 1.0).abs() < 1e-11);
        assert!((sorted[1] - 3.0).abs() < 1e-11);
        assert_eq!(evecs.shape(), (2, 2));

        let real_eigs = real_eigenvalues_dense(&sym).expect("real eigs");
        assert_eq!(real_eigs.len(), 2);

        let (u, s, vt) = svd_dense(&sym).expect("svd");
        assert_eq!(u.shape(), (2, 2));
        assert_eq!(s.len(), 2);
        assert_eq!(vt.shape(), (2, 2));

        let pinv = pseudoinverse_dense(&sym, 1e-12).expect("pinv");
        let id = &sym * &pinv;
        assert!((id[(0, 0)] - 1.0).abs() < 1e-10);

        let b = DenseVector::from_slice(&[3.0_f64, 3.0]);
        let x_ls = least_squares_dense(&sym, &b).expect("ls");
        assert!((x_ls[0] - 1.0).abs() < 1e-11 && (x_ls[1] - 1.0).abs() < 1e-11);

        let x_tik = tikhonov_solve_dense(&sym, &b, 0.0).expect("tikhonov");
        assert!((x_tik[0] - 1.0).abs() < 1e-11);
    }

    #[test]
    fn test_dense_determinant_singular_and_small_scale() {
        let singular = DenseMatrix::from_row_slice(2, 2, &[1.0_f64, 2.0, 2.0, 4.0]);
        assert_eq!(lu_determinant_dense(&singular), Ok(0.0));

        let zero_1x1 = DenseMatrix::from_row_slice(1, 1, &[0.0_f64]);
        assert_eq!(lu_determinant_dense(&zero_1x1), Ok(0.0));

        let empty = DenseMatrix::<f64>::from_row_slice(0, 0, &[]);
        assert_eq!(lu_determinant_dense(&empty), Ok(1.0));

        let tiny = DenseMatrix::from_row_slice(2, 2, &[2.0e-20_f64, 1.0e-20, 1.0e-20, 2.0e-20]);
        let det_tiny = lu_determinant_dense(&tiny).expect("small-scale nonsingular det");
        assert!((det_tiny - 3.0e-40).abs() <= 1e-52);

        let non_finite = DenseMatrix::from_row_slice(2, 2, &[1.0_f64, f64::NAN, 0.0, 1.0]);
        assert_eq!(
            lu_determinant_dense(&non_finite),
            Err(LinalgError::InvalidInput)
        );
    }

    #[test]
    fn test_dense_symmetric_eigen_rejects_asymmetric() {
        let asym = DenseMatrix::from_row_slice(2, 2, &[1.0_f64, 2.0, 0.0, 1.0]);
        assert_eq!(symmetric_eigen_dense(&asym), Err(LinalgError::InvalidInput));
    }
}

#[cfg(feature = "nalgebra")]
mod nalgebra_interop_tests {
    use crate::nalgebra_interop::{FromNalgebra, IntoNalgebra};
    use crate::{DenseMatrix, DenseVector, Mat3, Point3, Quat, Vec3};

    #[test]
    fn test_nalgebra_roundtrip_conversions() {
        let m = DenseMatrix::from_row_slice(2, 3, &[1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let na_m = m.clone().into_nalgebra();
        assert_eq!(na_m[(1, 2)], 6.0);
        let back_m = DenseMatrix::from_nalgebra(na_m);
        assert_eq!(back_m, m);

        let v = DenseVector::from_slice(&[7.0_f64, 8.0, 9.0]);
        assert_eq!(DenseVector::from_nalgebra(v.clone().into_nalgebra()), v);

        let p = Point3::new(1.0_f64, 2.0, 3.0);
        assert_eq!(Point3::from_nalgebra(p.into_nalgebra()), p);

        let q = Quat::from_axis_angle(Vec3::z(), 0.5_f64);
        let q2 = Quat::from_nalgebra(q.into_nalgebra());
        assert!((q.w - q2.w).abs() < 1e-12 && (q.z - q2.z).abs() < 1e-12);

        let m3 = Mat3::from_axis_angle(Vec3::y(), 0.4_f64);
        let m3_2 = Mat3::from_nalgebra(m3.into_nalgebra());
        assert_eq!(m3, m3_2);
    }
}
