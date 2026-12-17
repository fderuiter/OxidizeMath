//! Equilibrated Marquardt normal-equation assembly and damped step solver for [`super`].
// [cite:engine_opt]

use super::super::poly::symmetrize_upper;
use crate::error::FitError;
use math_scalars::series::PointSeries;
use math_scalars::{CompensatedDot, ComplexField, RealField};

pub(super) type NormalSystem<const M: usize> = ([[f64; M]; M], [f64; M], f64);

pub(super) fn solve_lm_damped_step<const M: usize>(
    jtj: &[[f64; M]; M],
    jtr: &[f64; M],
    k: usize,
    lambda: f64,
) -> Result<[f64; M], FitError> {
    if k == 0 || k > M || k > 8 {
        return Err(FitError::SingularMatrix);
    }
    let mut col_scale = [0.0_f64; 8];
    for (r, slot) in col_scale.iter_mut().enumerate().take(k) {
        *slot = if jtj[r][r] > 0.0 {
            ComplexField::sqrt(jtj[r][r])
        } else {
            0.0
        };
    }
    let mut flat_jtj = [0.0_f64; 64];
    let mut scaled_jtr = [0.0_f64; 8];
    for r in 0..k {
        let sr = col_scale[r];
        scaled_jtr[r] = if sr > 0.0 { jtr[r] / sr } else { 0.0 };
        for c in 0..k {
            let sc = col_scale[c];
            let idx = engine_linalg::mat_idx(r, c, k);
            flat_jtj[idx] = if sr > 0.0 && sc > 0.0 {
                if r == c { 1.0 } else { (jtj[r][c] / sr) / sc }
            } else {
                0.0
            };
        }
    }
    let mut scaled_delta = [0.0_f64; 8];
    let mut pivots = [0_usize; 8];
    let mut scratch = [0.0_f64; 128];
    engine_linalg::solve_damped_normal(
        &flat_jtj[..(k * k)],
        &scaled_jtr[..k],
        k,
        engine_linalg::DampingStyle::Marquardt {
            lambda,
            diag_floor: 1.0,
        },
        &mut scaled_delta[..k],
        &mut pivots[..k],
        &mut engine_linalg::LinalgWorkspace::new(&mut scratch),
    )?;
    let mut delta = [0.0_f64; M];
    for r in 0..k {
        delta[r] = if col_scale[r] > 0.0 {
            scaled_delta[r] / col_scale[r]
        } else {
            0.0
        };
    }
    Ok(delta)
}

pub(super) fn accumulate_normal_system<const M: usize, P, J>(
    points: &P,
    domain_ok: fn(f64, f64) -> bool,
    theta: &[f64; M],
    k: usize,
    norms: (f64, f64, f64),
    eval_jac: &J,
) -> Result<NormalSystem<M>, FitError>
where
    P: PointSeries + ?Sized,
    J: Fn(f64, &[f64; M]) -> (f64, [f64; M]),
{
    let (current_sse, y_norm, sse_zero) = norms;
    let mut jtj_acc = [[CompensatedDot::<f64>::new(); M]; M];
    let mut jtr_acc = [CompensatedDot::<f64>::new(); M];

    for idx in 0..points.len() {
        let p = points.point_at(idx);
        if !domain_ok(p[0], p[1]) {
            continue;
        }
        let (f_hat, jac) = eval_jac(p[0], theta);
        let r = p[1] - f_hat;
        if !r.is_finite() {
            return Err(FitError::SingularMatrix);
        }
        for row in 0..k {
            let jr = jac[row];
            if !jr.is_finite() {
                return Err(FitError::SingularMatrix);
            }
            jtr_acc[row].push(jr, r);
            for col in row..k {
                jtj_acc[row][col].push(jr, jac[col]);
            }
        }
    }

    let mut jtj = [[0.0_f64; M]; M];
    let mut jtr = [0.0_f64; M];
    let r_scale = ComplexField::sqrt(current_sse.max(0.0)).max(y_norm.rel_tol());
    let mut scaled_grad = 0.0_f64;
    let mut any_nonzero_col = false;
    for row in 0..k {
        jtr[row] = jtr_acc[row].total();
        for col in row..k {
            jtj[row][col] = jtj_acc[row][col].total();
        }
        let col_norm = jtj_acc[row][row].sqrt_nonneg();
        if col_norm > 0.0 {
            any_nonzero_col = true;
            if r_scale > 0.0 {
                scaled_grad = scaled_grad.max(jtr[row].abs() / (col_norm * r_scale));
            }
        }
    }
    if !any_nonzero_col && current_sse > sse_zero {
        return Err(FitError::SingularMatrix);
    }
    symmetrize_upper(&mut jtj, k);
    Ok((jtj, jtr, scaled_grad))
}
