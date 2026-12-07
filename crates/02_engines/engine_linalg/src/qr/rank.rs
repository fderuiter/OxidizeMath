// [cite:engine_linalg]
// [cite:advanced_linear_algebra]
//! Incremental condition estimation (`xLAIC1`-style) for column-pivoted Householder QR rank detection.

use crate::scalar::Scalar;
use crate::types::mat_idx;

fn step_incremental_smin<T: Scalar>(qr: &[T], n: usize, k: usize, smin: T, u_vec: &mut [T]) -> T {
    let gamma = qr[mat_idx(k, k, n)];
    let mut alpha = T::ZERO;
    for (i, &ui) in u_vec.iter().enumerate().take(k) {
        alpha += qr[mat_idx(i, k, n)] * ui;
    }
    let scale = gamma.abs().max(alpha.abs()).max(smin);
    if scale == T::ZERO {
        return T::ZERO;
    }
    let tg = gamma / scale;
    let ta = alpha / scale;
    let ts = smin / scale;

    let m11 = tg * tg + ta * ta;
    let m22 = ts * ts;
    let m12 = -ta * ts;
    let tau = T::HALF * (m11 - m22);
    let hyp = tau.hypot(m12);
    let lam_max = T::HALF * (m11 + m22) + hyp;
    let sigma_max = lam_max.max(T::MIN_POSITIVE).sqrt();

    let (s_phi, c_phi) = if m12 == T::ZERO {
        if m11 >= m22 {
            (T::ONE, T::ZERO)
        } else {
            (T::ZERO, T::ONE)
        }
    } else if tau >= T::ZERO {
        let d = tau + hyp;
        let nrm = d.hypot(m12);
        (d / nrm, m12 / nrm)
    } else {
        let d = -tau + hyp;
        let nrm = m12.hypot(d);
        (m12 / nrm, d / nrm)
    };

    let top_scale = (tg * s_phi) / sigma_max;
    let bot_val = (ts * c_phi - ta * s_phi) / sigma_max;
    for slot in u_vec.iter_mut().take(k) {
        *slot *= top_scale;
    }
    u_vec[k] = bot_val;
    smin * (tg.abs() / sigma_max)
}

pub(super) fn estimate_qr_rank<T: Scalar>(
    qr: &[T],
    m: usize,
    n: usize,
    col_norms: &mut [T],
) -> usize {
    let k_max = m.min(n);
    if k_max == 0 {
        return 0;
    }
    let r00 = qr[mat_idx(0, 0, n)].abs();
    if r00 == T::ZERO {
        return 0;
    }
    let rank_tol = T::from_usize(m.max(n)) * T::EPSILON * r00;
    if r00 <= rank_tol {
        return 0;
    }
    col_norms[0] = T::ONE;
    let mut smin = r00;
    let mut rank = 1;
    for k in 1..k_max {
        if qr[mat_idx(k, k, n)].abs() <= rank_tol {
            break;
        }
        smin = step_incremental_smin(qr, n, k, smin, col_norms);
        if smin <= rank_tol {
            break;
        }
        rank = k + 1;
    }
    rank
}
