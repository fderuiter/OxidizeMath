//! Unit tests and zero-allocation proofs for `#![no_std]` generalized real Schur (`QZ`) decomposition.

use crate::{
    GeneralizedEigenvalue, LinalgWorkspace, mat_idx, qz_reorder_stable, qz_schur,
    qz_schur_workspace_len,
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
