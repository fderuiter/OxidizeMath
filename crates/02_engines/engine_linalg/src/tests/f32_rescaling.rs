// [cite:engine_linalg]
// [cite:advanced_linear_algebra]

use crate::*;
use verified_engine::engine::VerifiedEngine;

#[test]
fn test_f32_norm_frobenius_and_spmv_mixed_scale_rescaling() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        // Mixed small/normal entries that previously flushed CompensatedDot<f32> to 0.0
        let a = [1.0e-8_f32, 0.0625, 0.0625, 0.0];
        let frob = norm_frobenius(&a, 2, 2).unwrap();
        let expected_frob = (2.0_f64 * 0.0625_f64 * 0.0625_f64 + 1.0e-16_f64).sqrt() as f32;
        assert!((frob - expected_frob).abs() <= 1.0e-6 * expected_frob);

        let a_hi = [3.0e25_f32, 4.0e25_f32];
        assert!((norm_frobenius(&a_hi, 1, 2).unwrap() - 5.0e25_f32).abs() / 5.0e25_f32 < 1.0e-6);

        let a_lo = [3.0e-25_f32, 4.0e-25_f32];
        assert!((norm_frobenius(&a_lo, 1, 2).unwrap() - 5.0e-25_f32).abs() / 5.0e-25_f32 < 1.0e-6);

        let row_ptr = [0_usize, 3, 6];
        let col_ind = [0_usize, 1, 2, 0, 1, 2];
        let vals = [1.0e-8_f32, 0.0625, 0.0625, -1.0e-8_f32, -0.0625, -0.0625];
        let csr = CsrMatrixView::new(2, 3, &row_ptr, &col_ind, &vals).unwrap();
        let x = [1.0e-8_f32, 0.125, 0.125];
        let mut y = [0.0_f32; 2];
        csr.spmv(&x, &mut y).unwrap();
        assert!((y[0] - 0.015625_f32).abs() <= 1.0e-7);
        assert!((y[1] + 0.015625_f32).abs() <= 1.0e-7);
    });
}

#[test]
fn test_f32_cg_solve_mixed_scale_rhs_converges() {
    let ((), _) = VerifiedEngine::run_verified(|| {
        // 3x3 SPD tridiagonal matrix with mixed-scale RHS whose r^T r triggers push_rescaled
        let row_ptr = [0_usize, 2, 5, 7];
        let col_ind = [0_usize, 1, 0, 1, 2, 1, 2];
        let vals = [4.0_f32, -0.25, -0.25, 4.0, -0.25, -0.25, 4.0];
        let a = CsrMatrixView::new(3, 3, &row_ptr, &col_ind, &vals).unwrap();
        let b = [1.0e-8_f32, 0.0625, 0.0625];
        let mut x = [0.0_f32; 3];
        let mut scratch = [0.0_f32; 32];

        let rep = cg_solve(
            &a,
            &b,
            &mut x,
            1.0e-6_f32,
            30,
            &mut LinalgWorkspace::new(&mut scratch[..cg_workspace_len(3)]),
        )
        .unwrap();
        assert!(rep.iterations > 0);
        assert!(rep.residual_norm <= 1.0e-5_f32);

        let mut ax = [0.0_f32; 3];
        a.spmv(&x, &mut ax).unwrap();
        for i in 0..3 {
            assert!(
                (ax[i] - b[i]).abs() <= 1.0e-6_f32,
                "residual mismatch at {i}: ax={} vs b={}",
                ax[i],
                b[i]
            );
        }
    });
}
