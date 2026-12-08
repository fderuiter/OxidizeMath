// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Unit and zero-allocation verification tests for [`crate::hermitian_eigen_jacobi`],
//! [`crate::real_schur_francis`], [`crate::real_eigenvalues_francis`], and `nalgebra_ops::eigen`.

extern crate std;

use crate::{
    Complex, ComplexField, LinalgError, LinalgWorkspace, SolverWorkspace, hermitian_eigen_jacobi,
    hermitian_eigen_workspace_len, mat_idx, real_eigenvalues_francis,
    real_eigenvalues_workspace_len, real_schur_francis, real_schur_workspace_len,
};

#[test]
fn hermitian_jacobi_reconstructs_av_eq_v_lambda_and_unitary_v_for_f64_and_f32() {
    // 4x4 complex Hermitian matrix (MUSIC-like steering covariance + non-trivial phases)
    let n = 4_usize;
    let mut a = [Complex::new(0.0_f64, 0.0); 16];
    let steering_1 = [
        Complex::new(1.0, 0.0),
        Complex::new(0.6, 0.8),
        Complex::new(-0.28, 0.96),
        Complex::new(-0.936, 0.352),
    ];
    let steering_2 = [
        Complex::new(1.0, 0.0),
        Complex::new(0.8, -0.6),
        Complex::new(0.28, -0.96),
        Complex::new(-0.352, -0.936),
    ];
    for r in 0..n {
        for c in 0..n {
            let s1 = steering_1[r] * steering_1[c].conj();
            let s2 = steering_2[r] * steering_2[c].conj();
            a[mat_idx(r, c, n)] = s1 * 5.0 + s2 * 2.5;
        }
        a[mat_idx(r, r, n)] += Complex::new(0.1, 0.0); // repeated noise floor 0.1 (multiplicity 2)
    }

    let mut eigvals = [0.0_f64; 4];
    let mut eigvecs = [Complex::new(0.0_f64, 0.0); 16];
    let mut scratch = [0.0_f64; hermitian_eigen_workspace_len(4)];
    let mut ws = LinalgWorkspace::new(&mut scratch);
    hermitian_eigen_jacobi(&a, n, &mut eigvals, &mut eigvecs, 60, &mut ws).unwrap();

    // Ascending order with two repeated noise eigenvalues == 0.1
    for i in 0..(n - 1) {
        assert!(eigvals[i] <= eigvals[i + 1] + 1.0e-12);
    }
    assert!((eigvals[0] - 0.1).abs() < 1.0e-12);
    assert!((eigvals[1] - 0.1).abs() < 1.0e-12);
    assert!(eigvals[2] > 2.0);
    assert!(eigvals[3] > 15.0);

    // Check A V = V Lambda and V^H V = I
    for c in 0..n {
        for r in 0..n {
            let mut av = Complex::new(0.0, 0.0);
            let mut vhv = Complex::new(0.0, 0.0);
            for k in 0..n {
                av += a[mat_idx(r, k, n)] * eigvecs[mat_idx(k, c, n)];
                vhv += eigvecs[mat_idx(k, r, n)].conj() * eigvecs[mat_idx(k, c, n)];
            }
            let expected_av = eigvecs[mat_idx(r, c, n)] * eigvals[c];
            assert!((av - expected_av).modulus() < 1.0e-11);
            let expected_id = if r == c { 1.0 } else { 0.0 };
            assert!((vhv - Complex::new(expected_id, 0.0)).modulus() < 1.0e-12);
        }
    }
}

#[test]
fn hermitian_jacobi_f32_2x2() {
    let a32 = [
        Complex::new(2.0_f32, 0.0),
        Complex::new(0.0, -1.0),
        Complex::new(0.0, 1.0),
        Complex::new(2.0, 0.0),
    ];
    let mut vals32 = [0.0_f32; 2];
    let mut vecs32 = [Complex::new(0.0_f32, 0.0); 4];
    let mut buf32 = [0.0_f32; hermitian_eigen_workspace_len(2)];
    let mut ws32 = LinalgWorkspace::new(&mut buf32);
    hermitian_eigen_jacobi(&a32, 2, &mut vals32, &mut vecs32, 40, &mut ws32).unwrap();
    assert!((vals32[0] - 1.0).abs() < 1.0e-5);
    assert!((vals32[1] - 3.0).abs() < 1.0e-5);
}

#[test]
fn francis_real_schur_handles_cyclic_companion_and_general_non_symmetric_matrices() {
    // 1. 3x3 cyclic permutation matrix (s = t = 0 without exceptional shift; eigenvalues: cube roots of 1)
    let perm3 = [0.0_f64, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let mut eigs3 = [Complex::new(0.0, 0.0); 3];
    let mut buf3 = [0.0_f64; real_eigenvalues_workspace_len(3)];
    let mut ws3 = LinalgWorkspace::new(&mut buf3);
    real_eigenvalues_francis(&perm3, 3, &mut eigs3, &mut ws3).unwrap();
    for z in &eigs3 {
        let cube = (*z) * (*z) * (*z);
        assert!(
            (cube - Complex::new(1.0, 0.0)).modulus() < 1.0e-11,
            "Expected cube root of unity, got {z:?}"
        );
    }

    // 2. 5x5 non-symmetric matrix with mixed real and complex-conjugate eigenvalues:
    // Full Schur decomposition check A = Q T Q^T and Q^T Q = I
    let n = 5_usize;
    let a5 = [
        2.1_f64, -1.4, 0.7, 0.2, -0.5, //
        1.8, 0.9, -0.3, 0.6, 0.1, //
        -0.4, 1.1, -1.5, 2.2, 0.3, //
        0.5, -0.7, -2.0, -1.2, 0.9, //
        0.2, 0.3, -0.1, -0.8, 3.4, //
    ];
    let mut t5 = [0.0_f64; 25];
    let mut q5 = [0.0_f64; 25];
    let mut eigs5 = [Complex::new(0.0, 0.0); 5];
    let mut buf5 = [0.0_f64; real_schur_workspace_len(5)];
    let mut ws5 = LinalgWorkspace::new(&mut buf5);
    real_schur_francis(&a5, n, &mut t5, Some(&mut q5), &mut eigs5, &mut ws5).unwrap();

    // Trace == sum of eigenvalues
    let trace_a: f64 = (0..n).map(|i| a5[mat_idx(i, i, n)]).sum();
    let sum_eigs: Complex<f64> = eigs5.iter().fold(Complex::new(0.0, 0.0), |acc, &z| acc + z);
    assert!((trace_a - sum_eigs.re).abs() < 1.0e-11);
    assert!(sum_eigs.im.abs() < 1.0e-11);

    // Orthogonality Q^T Q = I and reconstruction Q T Q^T = A
    for r in 0..n {
        for c in 0..n {
            let mut qtq = 0.0_f64;
            let mut qt_qt = 0.0_f64;
            for k in 0..n {
                qtq += q5[mat_idx(k, r, n)] * q5[mat_idx(k, c, n)];
                for l in 0..n {
                    qt_qt += q5[mat_idx(r, k, n)] * t5[mat_idx(k, l, n)] * q5[mat_idx(c, l, n)];
                }
            }
            let id = if r == c { 1.0 } else { 0.0 };
            assert!((qtq - id).abs() < 1.0e-12);
            assert!(
                (qt_qt - a5[mat_idx(r, c, n)]).abs() < 1.0e-11,
                "Schur reconstruction mismatch at ({r}, {c})"
            );
        }
    }
}

#[test]
fn eigensolvers_reject_bad_inputs_and_execute_with_zero_heap_allocations() {
    use verified_engine::engine::VerifiedEngine;

    let bad = [Complex::new(f64::NAN, 0.0)];
    let mut v = [0.0_f64; 1];
    let mut u = [Complex::new(0.0, 0.0); 1];
    let mut s = [0.0_f64; 2];
    let mut ws = LinalgWorkspace::new(&mut s);
    assert_eq!(
        hermitian_eigen_jacobi(&bad, 1, &mut v, &mut u, 10, &mut ws),
        Err(LinalgError::InvalidInput)
    );

    let a_real = [
        -1.0_f64, 2.0, 0.5, //
        -2.0, -1.0, 0.25, //
        0.0, -0.5, -3.0, //
    ];
    let a_herm = [
        Complex::new(4.0_f64, 0.0),
        Complex::new(1.0, -1.0),
        Complex::new(0.5, 0.25),
        Complex::new(1.0, 1.0),
        Complex::new(3.0, 0.0),
        Complex::new(-0.5, 0.75),
        Complex::new(0.5, -0.25),
        Complex::new(-0.5, -0.75),
        Complex::new(2.0, 0.0),
    ];
    let mut h_vals = [0.0_f64; 3];
    let mut h_vecs = [Complex::new(0.0_f64, 0.0); 9];
    let mut r_vals = [Complex::new(0.0_f64, 0.0); 3];
    let mut scratch = [0.0_f64; 64];

    let ((), _metrics) = VerifiedEngine::run_verified(|| {
        let mut ws_inner = LinalgWorkspace::new(&mut scratch);
        hermitian_eigen_jacobi(&a_herm, 3, &mut h_vals, &mut h_vecs, 40, &mut ws_inner).unwrap();
        ws_inner.reset();
        real_eigenvalues_francis(&a_real, 3, &mut r_vals, &mut ws_inner).unwrap();
    });
    assert!(r_vals.iter().all(|z| z.re < 0.0));
}

#[cfg(feature = "nalgebra")]
#[test]
fn promoted_nalgebra_ops_eigen_stability_and_natural_frequencies() {
    use crate::nalgebra_ops::eigen::{is_stable, natural_frequencies, try_is_stable};
    use nalgebra::DMatrix;

    // Non-normal damped oscillatory Hurwitz-stable system (eigenvalues -0.5 +- 2i)
    let damped = DMatrix::from_row_slice(2, 2, &[-0.5, -2.0, 2.0, -0.5]);
    assert!(is_stable(&damped));

    let unstable = DMatrix::from_row_slice(2, 2, &[0.1, -2.0, 2.0, 0.1]);
    assert!(!is_stable(&unstable));

    let non_square = DMatrix::from_row_slice(2, 3, &[1.0; 6]);
    assert_eq!(
        try_is_stable(&non_square),
        Err(LinalgError::DimensionMismatch)
    );
    assert!(!is_stable(&non_square));

    // Coupled spring-mass matrix with eigenvalues -4 and -9 => omega = 2, 3
    let sim = DMatrix::from_row_slice(2, 2, &[-6.5, 2.5, 2.5, -6.5]);
    let freqs = natural_frequencies(&sim);
    assert!(freqs.iter().any(|&f| (f - 2.0).abs() < 1.0e-10));
    assert!(freqs.iter().any(|&f| (f - 3.0).abs() < 1.0e-10));
}

#[test]
fn francis_real_schur_converges_on_shifted_cyclic_p4_plus_1e8_i() {
    let shift = 1.0e8_f64;
    let a = [
        shift, 0.0, 0.0, 1.0, //
        1.0, shift, 0.0, 0.0, //
        0.0, 1.0, shift, 0.0, //
        0.0, 0.0, 1.0, shift, //
    ];
    let mut t = [0.0_f64; 16];
    let mut q = [0.0_f64; 16];
    let mut eigs = [Complex::new(0.0, 0.0); 4];
    let mut buf = [0.0_f64; real_schur_workspace_len(4)];
    let mut ws = LinalgWorkspace::new(&mut buf);
    real_schur_francis(&a, 4, &mut t, Some(&mut q), &mut eigs, &mut ws).unwrap();

    // Eigenvalues are shift + {1, -1, i, -i} => (z - shift)^4 == 1
    for z in &eigs {
        let d = *z - Complex::new(shift, 0.0);
        let d4 = d * d * d * d;
        assert!(
            (d4 - Complex::new(1.0, 0.0)).modulus() < 1.0e-5,
            "Expected fourth root of unity offset by {shift}, got {z:?}"
        );
    }
    for r in 0..4 {
        for c in 0..4 {
            let mut qtq = 0.0_f64;
            let mut rec = 0.0_f64;
            for k in 0..4 {
                qtq += q[mat_idx(k, r, 4)] * q[mat_idx(k, c, 4)];
                for l in 0..4 {
                    rec += q[mat_idx(r, k, 4)] * t[mat_idx(k, l, 4)] * q[mat_idx(c, l, 4)];
                }
            }
            let id = if r == c { 1.0 } else { 0.0 };
            assert!((qtq - id).abs() < 1.0e-12);
            assert!((rec - a[mat_idx(r, c, 4)]).abs() / shift < 1.0e-12);
        }
    }
}

#[test]
fn francis_real_schur_handles_extreme_scales_1e200_and_1e_200() {
    // Dense 3x3 companion-like matrix with trace 3*scale and full Francis QR steps
    let base = [
        1.0_f64, -2.0, 0.5, //
        1.5, 0.5, -1.0, //
        -0.5, 1.0, 1.5, //
    ];
    let mut ref_t = [0.0_f64; 9];
    let mut ref_eigs = [Complex::new(0.0, 0.0); 3];
    let mut buf = [0.0_f64; real_schur_workspace_len(3)];
    let mut ws = LinalgWorkspace::new(&mut buf);
    real_schur_francis(&base, 3, &mut ref_t, None, &mut ref_eigs, &mut ws).unwrap();

    for scale in [1.0e200_f64, 1.0e-200_f64] {
        let mut a = [0.0_f64; 9];
        for (dst, &src) in a.iter_mut().zip(base.iter()) {
            *dst = src * scale;
        }
        let mut t = [0.0_f64; 9];
        let mut q = [0.0_f64; 9];
        let mut eigs = [Complex::new(0.0, 0.0); 3];
        ws.reset();
        real_schur_francis(&a, 3, &mut t, Some(&mut q), &mut eigs, &mut ws).unwrap();

        assert!(eigs.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
        for r in &ref_eigs {
            assert!(
                eigs.iter()
                    .any(|z| ((z.re / scale - r.re).hypot(z.im / scale - r.im)) < 1.0e-11),
                "Missing scaled eigenvalue {r:?} at scale {scale:e}, got {eigs:?}"
            );
        }
        for r in 0..3 {
            for c in 0..3 {
                let mut rec = 0.0_f64;
                for k in 0..3 {
                    for l in 0..3 {
                        rec += q[mat_idx(r, k, 3)]
                            * (t[mat_idx(k, l, 3)] / scale)
                            * q[mat_idx(c, l, 3)];
                    }
                }
                assert!((rec - base[mat_idx(r, c, 3)]).abs() < 1.0e-11);
            }
        }
    }
}

#[test]
fn hermitian_jacobi_handles_near_f64_max_and_zero_matrices() {
    // Near-f64::MAX 2x2 Hermitian matrix: [[3s, s(1 - i)], [s(1 + i), 3s]]
    // Eigenvalues: (3 - sqrt(2)) * s and (3 + sqrt(2)) * s
    let s = 1.0e307_f64;
    let a = [
        Complex::new(3.0 * s, 0.0),
        Complex::new(s, -s),
        Complex::new(s, s),
        Complex::new(3.0 * s, 0.0),
    ];
    let mut vals = [0.0_f64; 2];
    let mut vecs = [Complex::new(0.0, 0.0); 4];
    let mut buf = [0.0_f64; hermitian_eigen_workspace_len(2)];
    let mut ws = LinalgWorkspace::new(&mut buf);
    hermitian_eigen_jacobi(&a, 2, &mut vals, &mut vecs, 40, &mut ws).unwrap();

    assert!(vals.iter().all(|v| v.is_finite()));
    let exp0 = (3.0 - 2.0_f64.sqrt()) * s;
    let exp1 = (3.0 + 2.0_f64.sqrt()) * s;
    assert!((vals[0] - exp0).abs() / s < 1.0e-12);
    assert!((vals[1] - exp1).abs() / s < 1.0e-12);
    for r in 0..2 {
        for c in 0..2 {
            let mut vhv = Complex::new(0.0, 0.0);
            for k in 0..2 {
                vhv += vecs[mat_idx(k, r, 2)].conj() * vecs[mat_idx(k, c, 2)];
            }
            let id = if r == c { 1.0 } else { 0.0 };
            assert!((vhv - Complex::new(id, 0.0)).modulus() < 1.0e-12);
        }
    }

    // Zero Hermitian matrix guard (scale == 0.0)
    let zero = [Complex::new(0.0_f64, 0.0); 4];
    ws.reset();
    hermitian_eigen_jacobi(&zero, 2, &mut vals, &mut vecs, 10, &mut ws).unwrap();
    assert_eq!(vals, [0.0, 0.0]);
}
