//! Unit tests and zero-allocation proofs for `#![no_std]` generalized real Schur (`QZ`) decomposition.

use crate::{
    GeneralizedEigenvalue, LinalgError, LinalgWorkspace, extract_qz_eigenvalues, mat_idx,
    qz_reorder_by, qz_reorder_stable, qz_schur, qz_schur_workspace_len,
};

fn mat_mul_ref(a: &[f64], b: &[f64], n: usize) -> [f64; 16] {
    let mut out = [0.0_f64; 16];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += a[mat_idx(i, k, n)] * b[mat_idx(k, j, n)];
            }
            out[mat_idx(i, j, n)] = s;
        }
    }
    out
}

fn mat_mul_transpose_right_ref(a: &[f64], b: &[f64], n: usize) -> [f64; 16] {
    let mut out = [0.0_f64; 16];
    for i in 0..n {
        for j in 0..n {
            let mut s = 0.0;
            for k in 0..n {
                s += a[mat_idx(i, k, n)] * b[mat_idx(j, k, n)];
            }
            out[mat_idx(i, j, n)] = s;
        }
    }
    out
}

fn assert_qz_reconstruction(
    a: &[f64],
    b: &[f64],
    s: &[f64],
    t: &[f64],
    q: &[f64],
    z: &[f64],
    n: usize,
) {
    let qs = mat_mul_ref(q, s, n);
    let a_rec = mat_mul_transpose_right_ref(&qs, z, n);
    let qt = mat_mul_ref(q, t, n);
    let b_rec = mat_mul_transpose_right_ref(&qt, z, n);
    for i in 0..(n * n) {
        assert!(
            (a[i] - a_rec[i]).abs() < 1e-10,
            "A mismatch at {i}: {} vs {}",
            a[i],
            a_rec[i]
        );
        assert!(
            (b[i] - b_rec[i]).abs() < 1e-10,
            "B mismatch at {i}: {} vs {}",
            b[i],
            b_rec[i]
        );
    }
    // Check orthogonality Q^T Q = I and Z^T Z = I
    let qtq = mat_mul_transpose_right_ref(q, q, n);
    let ztz = mat_mul_transpose_right_ref(z, z, n);
    for i in 0..n {
        for j in 0..n {
            let exp = if i == j { 1.0 } else { 0.0 };
            assert!((qtq[mat_idx(i, j, n)] - exp).abs() < 1e-10);
            assert!((ztz[mat_idx(i, j, n)] - exp).abs() < 1e-10);
        }
    }
}

#[test]
fn test_qz_singular_pencil_and_reorder_stable() {
    // 3x3 pencil with singular B:
    // eigenvalues: 0.5 (stable), 2.0 (unstable), infinity (unstable)
    let a = [0.5, 1.0, 0.2, 0.0, 2.0, 0.5, 0.0, 0.0, 1.5];
    let b = [1.0, 0.3, 0.1, 0.0, 1.0, 0.4, 0.0, 0.0, 0.0];
    let mut s = [0.0_f64; 9];
    let mut t = [0.0_f64; 9];
    let mut q = [0.0_f64; 9];
    let mut z = [0.0_f64; 9];
    let mut eigs = [GeneralizedEigenvalue {
        alpha_re: 0.0,
        alpha_im: 0.0,
        beta: 1.0,
    }; 3];
    let mut buf = [0.0_f64; qz_schur_workspace_len(3)];
    let mut ws = LinalgWorkspace::new(&mut buf);

    qz_schur(
        &a,
        &b,
        3,
        &mut s,
        &mut t,
        Some(&mut q),
        Some(&mut z),
        &mut eigs,
        &mut ws,
    )
    .unwrap();
    assert_qz_reconstruction(&a, &b, &s, &t, &q, &z, 3);

    let n_stable = qz_reorder_stable(
        &mut s,
        &mut t,
        Some(&mut q),
        Some(&mut z),
        3,
        1e-9,
        &mut eigs,
        &mut ws,
    )
    .unwrap();
    assert_eq!(n_stable, 1);
    assert_qz_reconstruction(&a, &b, &s, &t, &q, &z, 3);
    assert!((eigs[0].modulus().unwrap() - 0.5).abs() < 1e-10);
}

#[test]
fn test_qz_complex_conjugate_and_reorder() {
    // 3x3 pencil: unstable real eigenvalue 3.0 in top-left, stable complex pair 0.5 +/- 0.5i in bottom-right
    let a = [3.0, 0.4, -0.2, 0.0, 0.5, -0.5, 0.0, 0.5, 0.5];
    let b = [1.0, 0.1, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let mut s = [0.0_f64; 9];
    let mut t = [0.0_f64; 9];
    let mut q = [0.0_f64; 9];
    let mut z = [0.0_f64; 9];
    let mut eigs = [GeneralizedEigenvalue {
        alpha_re: 0.0,
        alpha_im: 0.0,
        beta: 1.0,
    }; 3];
    let mut buf = [0.0_f64; qz_schur_workspace_len(3)];
    let mut ws = LinalgWorkspace::new(&mut buf);

    qz_schur(
        &a,
        &b,
        3,
        &mut s,
        &mut t,
        Some(&mut q),
        Some(&mut z),
        &mut eigs,
        &mut ws,
    )
    .unwrap();
    assert_qz_reconstruction(&a, &b, &s, &t, &q, &z, 3);

    let n_stable = qz_reorder_stable(
        &mut s,
        &mut t,
        Some(&mut q),
        Some(&mut z),
        3,
        1e-9,
        &mut eigs,
        &mut ws,
    )
    .unwrap();
    assert_eq!(n_stable, 2);
    assert_qz_reconstruction(&a, &b, &s, &t, &q, &z, 3);
    assert!(eigs[0].is_stable(1e-9));
    assert!(eigs[1].is_stable(1e-9));
    assert!(!eigs[2].is_stable(1e-9));
    assert!((eigs[2].modulus().unwrap() - 3.0).abs() < 1e-9);
}

#[test]
fn test_qz_2x2_nonzero_t12_real_and_complex() {
    // 1. Real-splitting 2x2 pencil with t12 != 0:
    // S = [[1, 2], [1, 3]], T = [[1, 1], [0, 1]] => S T^{-1} = [[1, 1], [1, 2]]
    // Eigenvalues: (3 +/- sqrt(5)) / 2
    let a_real = [1.0_f64, 2.0, 1.0, 3.0];
    let b_real = [1.0_f64, 1.0, 0.0, 1.0];
    let mut s = [0.0_f64; 4];
    let mut t = [0.0_f64; 4];
    let mut q = [0.0_f64; 4];
    let mut z = [0.0_f64; 4];
    let mut eigs = [GeneralizedEigenvalue {
        alpha_re: 0.0,
        alpha_im: 0.0,
        beta: 1.0,
    }; 2];
    let mut buf = [0.0_f64; qz_schur_workspace_len(2)];
    let mut ws = LinalgWorkspace::new(&mut buf);
    qz_schur(
        &a_real,
        &b_real,
        2,
        &mut s,
        &mut t,
        Some(&mut q),
        Some(&mut z),
        &mut eigs,
        &mut ws,
    )
    .unwrap();
    assert_qz_reconstruction(&a_real, &b_real, &s, &t, &q, &z, 2);
    assert_eq!(s[mat_idx(1, 0, 2)], 0.0);
    assert_eq!(t[mat_idx(1, 0, 2)], 0.0);
    let mut lambdas = [
        eigs[0].alpha_re / eigs[0].beta,
        eigs[1].alpha_re / eigs[1].beta,
    ];
    lambdas.sort_by(f64::total_cmp);
    let expected = [0.5 * (3.0 - 5.0_f64.sqrt()), 0.5 * (3.0 + 5.0_f64.sqrt())];
    assert!((lambdas[0] - expected[0]).abs() < 1e-11);
    assert!((lambdas[1] - expected[1]).abs() < 1e-11);

    // 2. Complex-conjugate 2x2 pencil with t12 != 0:
    // S = [[1, 0], [2, 1]], T = [[1, 1], [0, 1]] => S T^{-1} = [[1, -1], [2, -1]]
    // Characteristic polynomial: lam^2 + 1 = 0 => eigenvalues +/- i
    let a_cplx = [1.0_f64, 0.0, 2.0, 1.0];
    let b_cplx = [1.0_f64, 1.0, 0.0, 1.0];
    qz_schur(
        &a_cplx,
        &b_cplx,
        2,
        &mut s,
        &mut t,
        Some(&mut q),
        Some(&mut z),
        &mut eigs,
        &mut ws,
    )
    .unwrap();
    assert_qz_reconstruction(&a_cplx, &b_cplx, &s, &t, &q, &z, 2);
    for e in &eigs {
        assert!((e.alpha_re / e.beta).abs() < 1e-11);
        assert!(((e.alpha_im / e.beta).abs() - 1.0).abs() < 1e-11);
    }
}

#[test]
fn test_qz_small_scale_below_tol_and_swap_1e17() {
    // 1. Scale below tol=1e-9 (1e-12) and extreme scale 1e-200: modulus and is_stable stay scale-invariant.
    for scale in [1e-12_f64, 1e-200_f64, 1e200_f64] {
        let a = [0.5 * scale, 0.2 * scale, 0.0, 2.0 * scale];
        let b = [scale, 0.3 * scale, 0.0, scale];
        let mut s = [0.0_f64; 4];
        let mut t = [0.0_f64; 4];
        let mut eigs = [GeneralizedEigenvalue {
            alpha_re: 0.0,
            alpha_im: 0.0,
            beta: 1.0,
        }; 2];
        let mut buf = [0.0_f64; qz_schur_workspace_len(2)];
        let mut ws = LinalgWorkspace::new(&mut buf);
        qz_schur(&a, &b, 2, &mut s, &mut t, None, None, &mut eigs, &mut ws).unwrap();
        let mut mods = [eigs[0].modulus().unwrap(), eigs[1].modulus().unwrap()];
        mods.sort_by(f64::total_cmp);
        assert!((mods[0] - 0.5).abs() < 1e-11);
        assert!((mods[1] - 2.0).abs() < 1e-11);
        assert_eq!(eigs.iter().filter(|e| e.is_stable(1e-9)).count(), 1);
    }

    // 2. swap_1x1_1x1 near 1e-17 moves stable eigenvalue 0.5 ahead of unstable 2.0.
    let sc = 1e-17_f64;
    let mut s = [2.0 * sc, 0.5 * sc, 0.0, 0.5 * sc];
    let mut t = [sc, 0.25 * sc, 0.0, sc];
    let mut q = [1.0_f64, 0.0, 0.0, 1.0];
    let mut z = [1.0_f64, 0.0, 0.0, 1.0];
    let mut eigs = [GeneralizedEigenvalue {
        alpha_re: 0.0,
        alpha_im: 0.0,
        beta: 1.0,
    }; 2];
    let mut ws = LinalgWorkspace::<f64>::empty();
    let n_stable = qz_reorder_stable(
        &mut s,
        &mut t,
        Some(&mut q),
        Some(&mut z),
        2,
        1e-9,
        &mut eigs,
        &mut ws,
    )
    .unwrap();
    assert_eq!(n_stable, 1);
    assert!((eigs[0].modulus().unwrap() - 0.5).abs() < 1e-11);
    assert!((eigs[1].modulus().unwrap() - 2.0).abs() < 1e-11);
}

#[test]
fn test_qz_reorder_and_extract_validation() {
    let mut s = [1.0_f64, 0.0, 0.0, 2.0];
    let mut t = [1.0_f64, 0.0, 0.0, 1.0];
    let mut bad_q = [1.0_f64; 3];
    let mut good_q = [1.0_f64, 0.0, 0.0, 1.0];
    let mut nan_z = [1.0_f64, f64::NAN, 0.0, 1.0];
    let mut eigs = [GeneralizedEigenvalue {
        alpha_re: 0.0,
        alpha_im: 0.0,
        beta: 1.0,
    }; 2];
    let mut ws = LinalgWorkspace::<f64>::empty();

    assert_eq!(
        qz_reorder_by(
            &mut s,
            &mut t,
            Some(&mut bad_q),
            None,
            2,
            &mut eigs,
            |e| e.is_stable(1e-9),
            &mut ws,
        ),
        Err(LinalgError::DimensionMismatch)
    );
    assert_eq!(
        qz_reorder_by(
            &mut s,
            &mut t,
            Some(&mut good_q),
            Some(&mut nan_z),
            2,
            &mut eigs,
            |e| e.is_stable(1e-9),
            &mut ws,
        ),
        Err(LinalgError::InvalidInput)
    );
    s[0] = f64::INFINITY;
    assert_eq!(
        qz_reorder_by(
            &mut s,
            &mut t,
            None,
            None,
            2,
            &mut eigs,
            |e| e.is_stable(1e-9),
            &mut ws,
        ),
        Err(LinalgError::InvalidInput)
    );
    assert_eq!(
        extract_qz_eigenvalues(&s, &t, usize::MAX, &mut eigs),
        Err(LinalgError::DimensionMismatch)
    );
}

fn zero_eig<T: crate::Scalar>() -> GeneralizedEigenvalue<T> {
    GeneralizedEigenvalue {
        alpha_re: T::ZERO,
        alpha_im: T::ZERO,
        beta: T::ONE,
    }
}

#[test]
fn test_qz_repeated_infinite_eigenvalue_swaps_1x1_and_2x2() {
    let mut ws = LinalgWorkspace::<f64>::empty();
    let (a2, b2) = ([0.5_f64, 1.3, 0.0, 2.7], [1.0_f64, 0.7, 0.0, 0.0]);
    let (mut s2, mut t2) = (a2, b2);
    let (mut q2, mut z2) = ([1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]);
    let mut eigs2 = [zero_eig::<f64>(); 2];
    for iter in 0..6 {
        let sel_inf = iter % 2 == 0;
        let k = qz_reorder_by(
            &mut s2,
            &mut t2,
            Some(&mut q2),
            Some(&mut z2),
            2,
            &mut eigs2,
            |e| e.modulus().is_none() == sel_inf,
            &mut ws,
        )
        .unwrap();
        assert_eq!(k, 1);
        assert_qz_reconstruction(&a2, &b2, &s2, &t2, &q2, &z2, 2);
        let inf = usize::from(!sel_inf);
        assert_eq!(eigs2[inf].beta, 0.0);
        assert!(!eigs2[inf].beta.is_sign_negative() && eigs2[inf].modulus().is_none());
        assert!((eigs2[1 - inf].modulus().unwrap() - 0.5).abs() < 1e-11);
    }

    let a3 = [1.7_f64, 0.4, -0.3, 0.0, 0.5, -0.5, 0.0, 0.5, 0.5];
    let b3 = [0.0_f64, 0.6, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let (mut s3, mut t3) = (a3, b3);
    let (mut q3, mut z3) = (
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    );
    let mut eigs3 = [zero_eig::<f64>(); 3];
    for iter in 0..6 {
        let sel_stable = iter % 2 == 0;
        let k = qz_reorder_by(
            &mut s3,
            &mut t3,
            Some(&mut q3),
            Some(&mut z3),
            3,
            &mut eigs3,
            |e| e.is_stable(1e-9) == sel_stable,
            &mut ws,
        )
        .unwrap();
        assert_eq!(k, if sel_stable { 2 } else { 1 });
        assert_qz_reconstruction(&a3, &b3, &s3, &t3, &q3, &z3, 3);
        let inf = if sel_stable { 2 } else { 0 };
        assert_eq!(eigs3[inf].beta, 0.0);
        assert!(!eigs3[inf].beta.is_sign_negative() && eigs3[inf].modulus().is_none());
        assert_eq!(t3[mat_idx(inf, inf, 3)], 0.0);
    }
}

#[test]
fn test_qz_reorder_stable_scaled_2x2_f64_and_f32() {
    let sc64 = 1e-20_f64;
    let mut s64 = [3.0, 0.4, -0.2, 0.0, 0.5, -0.5, 0.0, 0.5, 0.5].map(|v| v * sc64);
    let mut t64 = [1.0, 0.1, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0].map(|v| v * sc64);
    let mut eigs64 = [zero_eig::<f64>(); 3];
    let mut ws64 = LinalgWorkspace::<f64>::empty();
    let k64 = qz_reorder_stable(
        &mut s64,
        &mut t64,
        None,
        None,
        3,
        1e-9,
        &mut eigs64,
        &mut ws64,
    )
    .unwrap();
    assert_eq!(k64, 2);
    assert!(eigs64[0].is_stable(1e-9) && eigs64[1].is_stable(1e-9));
    assert!((eigs64[2].modulus().unwrap() - 3.0).abs() < 1e-9);

    let sc32 = 1e-10_f32;
    let mut s32 = [3.0_f32, 0.4, -0.2, 0.0, 0.5, -0.5, 0.0, 0.5, 0.5].map(|v| v * sc32);
    let mut t32 = [1.0_f32, 0.1, 0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0].map(|v| v * sc32);
    let mut eigs32 = [zero_eig::<f32>(); 3];
    let mut ws32 = LinalgWorkspace::<f32>::empty();
    let k32 = qz_reorder_stable(
        &mut s32,
        &mut t32,
        None,
        None,
        3,
        1e-4,
        &mut eigs32,
        &mut ws32,
    )
    .unwrap();
    assert_eq!(k32, 2);
    assert!(eigs32[0].is_stable(1e-4) && eigs32[1].is_stable(1e-4));
    assert!((eigs32[2].modulus().unwrap() - 3.0).abs() < 1e-4);
}

#[test]
fn test_qz_neg_zero_and_partial_zero_2x2_extraction() {
    let mut eigs = [zero_eig::<f64>(); 2];
    let (mut s_nz, mut t_nz) = ([1.0_f64, 0.0, 0.0, 2.0], [-0.0_f64, 0.0, 0.0, 1.0]);
    extract_qz_eigenvalues(&s_nz, &t_nz, 2, &mut eigs).unwrap();
    assert_eq!(eigs[0].beta, 0.0);
    assert!(!eigs[0].beta.is_sign_negative() && eigs[0].modulus().is_none());
    let mut ws = LinalgWorkspace::<f64>::empty();
    qz_reorder_by(
        &mut s_nz,
        &mut t_nz,
        None,
        None,
        2,
        &mut eigs,
        |_| false,
        &mut ws,
    )
    .unwrap();
    assert!(!t_nz[0].is_sign_negative() && !eigs[0].beta.is_sign_negative());

    // Partial-zero 2x2 block: S = [[2, 1], [1, 3]], T = [[1, 0], [0, 0]] -> 5/3 and infinity.
    let s_p = [2.0_f64, 1.0, 1.0, 3.0];
    extract_qz_eigenvalues(&s_p, &[1.0, 0.0, 0.0, 0.0], 2, &mut eigs).unwrap();
    assert!((eigs[0].alpha_re / eigs[0].beta - 5.0 / 3.0).abs() < 1e-12 && eigs[0].beta > 0.0);
    assert_eq!(eigs[1].beta, 0.0);
    assert!(eigs[1].modulus().is_none());

    // Both T diagonals zero with s21 * t12 != 0: det(S - lam T) = 5 + 2*lam -> -5/2 and infinity.
    extract_qz_eigenvalues(&s_p, &[0.0, 2.0, 0.0, 0.0], 2, &mut eigs).unwrap();
    assert!((eigs[0].alpha_re / eigs[0].beta + 2.5).abs() < 1e-12 && eigs[0].beta > 0.0);
    assert!(eigs[1].modulus().is_none());

    // All-zero T block -> two infinite eigenvalues.
    extract_qz_eigenvalues(&s_p, &[0.0; 4], 2, &mut eigs).unwrap();
    assert!(eigs[0].modulus().is_none() && eigs[1].modulus().is_none());
}
