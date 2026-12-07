// [cite:engine_linalg]
// [cite:advanced_linear_algebra]

use crate::*;
use verified_engine::engine::VerifiedEngine;

#[test]
fn test_svd_jacobi_zero_mode_orthogonality_and_zero_matrices() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        let a = [0.0_f64, 1.0, 0.0, 0.0];
        let (mut u, mut s, mut vt) = ([0.0_f64; 4], [0.0_f64; 2], [0.0_f64; 4]);
        let mut scratch = [0.0_f64; 32];
        svd_jacobi(
            &a,
            (2, 2),
            &mut u,
            &mut s,
            &mut vt,
            32,
            &mut LinalgWorkspace::new(&mut scratch),
        )
        .unwrap();
        assert!((s[0] - 1.0).abs() < 1e-13 && s[1] == 0.0);
        let id = [1.0, 0.0, 0.0, 1.0];
        for i in 0..2 {
            for j in 0..2 {
                let utu = u[mat_idx(0, i, 2)] * u[mat_idx(0, j, 2)]
                    + u[mat_idx(1, i, 2)] * u[mat_idx(1, j, 2)];
                let vvt = vt[mat_idx(i, 0, 2)] * vt[mat_idx(j, 0, 2)]
                    + vt[mat_idx(i, 1, 2)] * vt[mat_idx(j, 1, 2)];
                let rec = u[mat_idx(i, 0, 2)] * s[0] * vt[mat_idx(0, j, 2)]
                    + u[mat_idx(i, 1, 2)] * s[1] * vt[mat_idx(1, j, 2)];
                let idx = mat_idx(i, j, 2);
                assert!((utu - id[idx]).abs() < 1e-13);
                assert!((vvt - id[idx]).abs() < 1e-13);
                assert!((rec - a[idx]).abs() < 1e-13);
            }
        }

        let z = [0.0_f64; 6];
        let (mut uz, mut sz, mut vtz) = ([0.0_f64; 4], [1.0_f64; 2], [0.0_f64; 6]);
        let mut z_ws = [0.0_f64; 64];
        svd_jacobi(
            &z,
            (2, 3),
            &mut uz,
            &mut sz,
            &mut vtz,
            8,
            &mut LinalgWorkspace::new(&mut z_ws),
        )
        .unwrap();
        assert_eq!(sz, [0.0, 0.0]);
        assert_eq!(uz, id);
        svd_bidiagonal(
            &z,
            2,
            3,
            &mut uz,
            &mut sz,
            &mut vtz,
            &mut LinalgWorkspace::new(&mut z_ws),
        )
        .unwrap();
        assert_eq!(sz, [0.0, 0.0]);
        assert_eq!(uz, id);
    });
}

#[test]
fn test_svd_equilibration_extreme_scales() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        for scale32 in [1.0e20_f32, 1.0e-23_f32] {
            let a32 = [3.0 * scale32, 0.0, 0.0, 4.0 * scale32];
            let (mut u, mut s, mut vt) = ([0.0_f32; 4], [0.0_f32; 2], [0.0_f32; 4]);
            let mut ws = [0.0_f32; 32];
            svd_jacobi(
                &a32,
                (2, 2),
                &mut u,
                &mut s,
                &mut vt,
                32,
                &mut LinalgWorkspace::new(&mut ws),
            )
            .unwrap();
            assert!(((s[0] - 4.0 * scale32) / (4.0 * scale32)).abs() < 1e-5);
            assert!(((s[1] - 3.0 * scale32) / (3.0 * scale32)).abs() < 1e-5);
        }
        for scale64 in [1.0e160_f64, 1.0e-165_f64] {
            let a64 = [3.0 * scale64, 1.0 * scale64, 1.0 * scale64, 3.0 * scale64];
            let b64 = [4.0 * scale64, 4.0 * scale64];
            let (mut x64, mut ws64) = ([0.0_f64; 2], [0.0_f64; 64]);
            let sn = norm_spectral(&a64, 2, 2, &mut LinalgWorkspace::new(&mut ws64)).unwrap();
            assert!(((sn - 4.0 * scale64) / (4.0 * scale64)).abs() < 1e-12);
            tikhonov_solve(
                &a64,
                2,
                2,
                &b64,
                2.0 * scale64,
                &mut x64,
                &mut LinalgWorkspace::new(&mut ws64),
            )
            .unwrap();
            assert!((x64[0] - 0.8).abs() < 1e-12 && (x64[1] - 0.8).abs() < 1e-12);
        }
    });
}

#[test]
fn test_svd_and_tikhonov_exact_wide_9x10_scratch() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        assert_eq!(svd_jacobi_workspace_len(9, 10), 432);
        assert_eq!(svd_bidiagonal_workspace_len(9, 10), 459);
        let mut wide = [0.0_f64; 90];
        for i in 0..9 {
            wide[mat_idx(i, i, 10)] = (i + 2) as f64;
            wide[mat_idx(i, i + 1, 10)] = 0.5;
        }
        let (mut u9, mut s9, mut vt9) = ([0.0_f64; 81], [0.0_f64; 9], [0.0_f64; 90]);
        let mut ws_j = [0.0_f64; svd_jacobi_workspace_len(9, 10)];
        svd_jacobi(
            &wide,
            (9, 10),
            &mut u9,
            &mut s9,
            &mut vt9,
            64,
            &mut LinalgWorkspace::new(&mut ws_j),
        )
        .unwrap();
        let mut ws_b = [0.0_f64; svd_bidiagonal_workspace_len(9, 10)];
        svd_bidiagonal(
            &wide,
            9,
            10,
            &mut u9,
            &mut s9,
            &mut vt9,
            &mut LinalgWorkspace::new(&mut ws_b),
        )
        .unwrap();
        let (rhs9, mut x10) = ([1.0_f64; 9], [0.0_f64; 10]);
        let mut ws_t = [0.0_f64; tikhonov_workspace_len(9, 10)];
        tikhonov_solve(
            &wide,
            9,
            10,
            &rhs9,
            0.1,
            &mut x10,
            &mut LinalgWorkspace::new(&mut ws_t),
        )
        .unwrap();
        assert!(s9[0] > 9.0 && x10.iter().all(|v| v.is_finite()));
    });
}

#[test]
fn test_gmres_inconsistent_breakdown_and_consistent_singular_prefix() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        let row_ptr = [0_usize, 3, 6, 9];
        let col_ind = [0_usize, 1, 2, 0, 1, 2, 0, 1, 2];
        let rank1_vals = [3.0_f64, -1.0, 2.0, 6.0, -2.0, 4.0, -3.0, 1.0, -2.0];
        let csr_r1 = CsrMatrixView::new(3, 3, &row_ptr, &col_ind, &rank1_vals).unwrap();
        let b_inconsistent = [10.0_f64, -25.0, 15.0];
        let (mut x_bad, mut scratch) = ([0.0_f64; 3], [0.0_f64; 128]);
        assert_eq!(
            gmres_solve(
                &csr_r1,
                &b_inconsistent,
                &mut x_bad,
                3,
                1e-12,
                4,
                &mut LinalgWorkspace::new(&mut scratch),
            ),
            Err(LinalgError::SingularMatrix)
        );

        let lap_vals = [2.0_f64, -1.0, -1.0, -1.0, 2.0, -1.0, -1.0, -1.0, 2.0];
        let csr_lap = CsrMatrixView::new(3, 3, &row_ptr, &col_ind, &lap_vals).unwrap();
        let b_consistent = [3.0_f64, 0.0, -3.0];
        let mut x_ok = [0.0_f64; 3];
        let rep = gmres_solve(
            &csr_lap,
            &b_consistent,
            &mut x_ok,
            3,
            1e-12,
            4,
            &mut LinalgWorkspace::new(&mut scratch),
        )
        .unwrap();
        let mut ax = [0.0_f64; 3];
        csr_lap.spmv(&x_ok, &mut ax).unwrap();
        let true_res = ((b_consistent[0] - ax[0]).powi(2)
            + (b_consistent[1] - ax[1]).powi(2)
            + (b_consistent[2] - ax[2]).powi(2))
        .sqrt();
        assert!(true_res < 1e-11);
        assert!((rep.residual_norm - true_res).abs() < 1e-14);
    });
}

#[test]
fn test_psd_cholesky_preserves_covariance_on_subthreshold_leading_diagonal() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        let a2 = [1.0e-14_f64, 1.0e-7, 1.0e-7, 1.0];
        let (mut l2, mut rec2, mut ws) = ([0.0_f64; 4], [0.0_f64; 4], [0.0_f64; 64]);
        cholesky_semidefinite(
            &a2,
            &mut l2,
            2,
            1e-12,
            1e-10,
            &mut LinalgWorkspace::new(&mut ws),
        )
        .unwrap();
        assert_eq!(l2[mat_idx(0, 1, 2)], 0.0);
        mat_mul_transpose_right(&l2, 2, 2, &l2, 2, &mut rec2).unwrap();
        for i in 0..4 {
            assert!((rec2[i] - a2[i]).abs() < 1e-15);
        }

        let a3 = [0.0_f64, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 2.0];
        let (mut l3, mut rec3) = ([0.0_f64; 9], [0.0_f64; 9]);
        cholesky_semidefinite(
            &a3,
            &mut l3,
            3,
            1e-12,
            1e-10,
            &mut LinalgWorkspace::new(&mut ws),
        )
        .unwrap();
        for r in 0..3 {
            for c in (r + 1)..3 {
                assert_eq!(l3[mat_idx(r, c, 3)], 0.0);
            }
            if l3[mat_idx(r, r, 3)] == 0.0 {
                for sub_r in (r + 1)..3 {
                    assert_eq!(l3[mat_idx(sub_r, r, 3)], 0.0);
                }
            }
        }
        mat_mul_transpose_right(&l3, 3, 3, &l3, 3, &mut rec3).unwrap();
        for i in 0..9 {
            assert!((rec3[i] - a3[i]).abs() < 1e-13);
        }
    });
}

#[test]
fn test_multiscale_lu_and_equilibrated_damped_normal() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        let a_ms = [1.0e20_f64, 1.0, 1.0, 1.0];
        let b_ms = [1.0e20_f64 + 2.0, 3.0];
        let (mut x_ms, mut piv2, mut ws2) = ([0.0_f64; 2], [0_usize; 2], [0.0_f64; 16]);
        lu_solve(
            &a_ms,
            &b_ms,
            &mut x_ms,
            2,
            &mut piv2,
            &mut LinalgWorkspace::new(&mut ws2),
        )
        .unwrap();
        assert!((x_ms[0] - 1.0).abs() < 1e-12 && (x_ms[1] - 2.0).abs() < 1e-12);

        let a_diag = [1.0e20_f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0e-20];
        let b_diag = [1.0e20_f64, -2.0, 3.0e-20];
        let (mut x_d, mut piv3, mut ws3) = ([0.0_f64; 3], [0_usize; 3], [0.0_f64; 16]);
        lu_solve(
            &a_diag,
            &b_diag,
            &mut x_d,
            3,
            &mut piv3,
            &mut LinalgWorkspace::new(&mut ws3),
        )
        .unwrap();
        assert!((x_d[0] - 1.0).abs() < 1e-13 && (x_d[2] - 3.0).abs() < 1e-13);

        let h_ms = [1.0_f64, 1.0e18, 1.0e18, 1.0e36];
        let g_ms = [3.001_f64, 3.002e18];
        let mut delta = [0.0_f64; 2];
        let mut ws_dn = [0.0_f64; damped_normal_workspace_len(2)];
        solve_damped_normal(
            &h_ms,
            &g_ms,
            2,
            DampingStyle::Marquardt {
                lambda: 1e-3,
                diag_floor: 0.0,
            },
            &mut delta,
            &mut piv2,
            &mut LinalgWorkspace::new(&mut ws_dn),
        )
        .unwrap();
        assert!((delta[0] - 1.0).abs() < 1e-11);
        assert!(((delta[1] - 2.0e-18) / 2.0e-18).abs() < 1e-11);
    });
}

#[test]
fn test_kahan_qr_rank_and_qr_or_svd_fallback() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        const N: usize = 72;
        let (c, s) = (0.5_f64, 0.75_f64.sqrt());
        let mut kahan = [0.0_f64; N * N];
        let mut scale_i = 1.0_f64;
        for i in 0..N {
            kahan[mat_idx(i, i, N)] = scale_i;
            for j in (i + 1)..N {
                kahan[mat_idx(i, j, N)] = -c * scale_i;
            }
            scale_i *= s;
        }
        let (rhs_k, mut x_qr, mut perm_k) = ([1.0_f64; N], [0.0_f64; N], [0_usize; N]);
        let mut ws_qr = [0.0_f64; qr_least_squares_workspace_len(N, N)];
        let qr_rank = qr_solve_least_squares(
            &kahan,
            N,
            N,
            &rhs_k,
            &mut x_qr,
            &mut perm_k,
            &mut LinalgWorkspace::new(&mut ws_qr),
        )
        .unwrap();
        assert!(qr_rank < N);
        let mut ws_svd = [0.0_f64; qr_or_svd_workspace_len(N, N)];
        let svd_rank = qr_or_svd_solve(
            &kahan,
            N,
            N,
            &rhs_k,
            &mut x_qr,
            &mut perm_k,
            &mut LinalgWorkspace::new(&mut ws_svd),
        )
        .unwrap();
        assert!(svd_rank < N && x_qr.iter().all(|v| v.is_finite() && v.abs() < 1.0e15));
    });
}
