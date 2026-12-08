//! Statistical Regression Models.
//!
//! Implementations of regression analysis techniques.

use math_scalars::{DenseMatrix as DMatrix, DenseVector as DVector};

/// Multivariate Linear Regression.
///
/// Models the relationship between dependent variable $Y$ and independent variables $\tilde{X}$.
///
/// $$ Y = \tilde{X}B + E $$
///
/// # Arguments
///
/// * `features` ($\tilde{X}$) - Matrix of input features (n_samples x n_features). Should include bias column if needed.
/// * `targets` ($Y$) - Vector of target values (n_samples x 1).
///
/// # Returns
///
fn apply_householder_column(
    r: &mut DMatrix<f64>,
    qtb: &mut DVector<f64>,
    v: &[f64],
    k: usize,
    beta: f64,
) {
    let (m, n) = (r.nrows(), r.ncols());
    for j in k..n {
        let dot: f64 = (k..m).map(|i| v[i] * r[(i, j)]).sum();
        let scale = beta * dot;
        for i in k..m {
            r[(i, j)] -= scale * v[i];
        }
    }
    let dot_b: f64 = (k..m).map(|i| v[i] * qtb[i]).sum();
    let scale_b = beta * dot_b;
    for i in k..m {
        qtb[i] -= scale_b * v[i];
    }
}

/// * `Option<DenseVector<f64>>` - The coefficient vector $B$ (n_features x 1).
fn householder_qr_solve(features: &DMatrix<f64>, targets: &DVector<f64>) -> Option<DVector<f64>> {
    let (m, n) = (features.nrows(), features.ncols());
    let mut r = features.clone();
    let mut qtb = targets.clone();
    let mut v = vec![0.0_f64; m];

    for k in 0..n {
        let norm: f64 = (k..m).map(|i| r[(i, k)] * r[(i, k)]).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        let sign = if r[(k, k)] >= 0.0 { 1.0 } else { -1.0 };
        let u0 = r[(k, k)] + sign * norm;
        v[k] = 1.0;
        let mut beta_denom = 1.0_f64;
        for i in (k + 1)..m {
            let vi = r[(i, k)] / u0;
            v[i] = vi;
            beta_denom += vi * vi;
        }
        apply_householder_column(&mut r, &mut qtb, &v, k, 2.0 / beta_denom);
    }

    let max_diag = (0..n).map(|i| r[(i, i)].abs()).fold(0.0_f64, f64::max);
    let r_tol = max_diag * f64::EPSILON * (m.max(n) as f64);
    if max_diag <= 0.0 || !(0..n).all(|i| r[(i, i)].abs() > r_tol) {
        return None;
    }

    let mut x = DVector::zeros(n);
    for i in (0..n).rev() {
        let mut sum = qtb[i];
        for j in (i + 1)..n {
            sum -= r[(i, j)] * x[j];
        }
        x[i] = sum / r[(i, i)];
    }
    Some(x)
}

fn symmetric_jacobi_pinv_solve(
    xtx: &DMatrix<f64>,
    xty: &DVector<f64>,
    tol_scale: f64,
) -> Option<DVector<f64>> {
    let n = xtx.nrows();
    let mut a = xtx.clone();
    let mut v = DMatrix::identity(n, n);
    for _ in 0..64 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[(p, q)];
                max_off = max_off.max(apq.abs());
                if apq.abs() <= 1e-14 {
                    continue;
                }
                let tau = (a[(q, q)] - a[(p, p)]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[(p, p)] -= t * apq;
                a[(q, q)] += t * apq;
                a[(p, q)] = 0.0;
                a[(q, p)] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[(r, p)];
                        let arq = a[(r, q)];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[(r, p)] = nrp;
                        a[(p, r)] = nrp;
                        a[(r, q)] = nrq;
                        a[(q, r)] = nrq;
                    }
                    let vrp = v[(r, p)];
                    let vrq = v[(r, q)];
                    v[(r, p)] = c * vrp - s * vrq;
                    v[(r, q)] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-13 {
            break;
        }
    }
    let max_ev = (0..n).fold(0.0_f64, |acc, i| acc.max(a[(i, i)]));
    if max_ev <= 0.0 {
        return None;
    }
    let tol = max_ev * tol_scale;
    let vt_b = v.tr_mul(xty);
    let mut scaled = DVector::zeros(n);
    for i in 0..n {
        if a[(i, i)] > tol {
            scaled[i] = vt_b[i] / a[(i, i)];
        }
    }
    Some(&v * &scaled)
}

/// Solves ordinary least squares $\min_\beta \|X\beta - y\|_2$ via Jacobi eigendecomposition of $X^T X$.
#[verified_engine::verified]
pub fn multivariate_linear_regression(
    features: &DMatrix<f64>,
    targets: &DVector<f64>,
) -> Option<DVector<f64>> {
    let m = features.nrows();
    let n = features.ncols();
    if m == 0
        || n == 0
        || m != targets.len()
        || features.iter().any(|v| !v.is_finite())
        || targets.iter().any(|v| !v.is_finite())
    {
        return None;
    }
    if m >= n
        && let Some(sol) = householder_qr_solve(features, targets)
    {
        return Some(sol);
    }
    let xt = features.transpose();
    let xtx = &xt * features;
    let xty = features.tr_mul(targets);
    symmetric_jacobi_pinv_solve(&xtx, &xty, f64::EPSILON * (m.max(n) as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[verified_engine::verified]
    fn test_multivariate_regression() {
        // y = 2x1 + 3x2 + 1
        // x1, x2 -> y
        // 1, 1 -> 6
        // 1, 2 -> 9
        // 2, 1 -> 8
        // Design matrix X (add column of 1s for bias at end or beginning)
        // Let's put bias first: [1, x1, x2]
        let x_data = vec![1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 2.0, 1.0];
        let x = DMatrix::from_row_slice(3, 3, &x_data);
        let y = DVector::from_column_slice(&[6.0, 9.0, 8.0]);

        let b = multivariate_linear_regression(&x, &y).unwrap();
        // Expect [1, 2, 3]
        assert!((b[0] - 1.0).abs() < math_commons::registry::TOLERANCE_FAST);
        assert!((b[1] - 2.0).abs() < math_commons::registry::TOLERANCE_FAST);
        assert!((b[2] - 3.0).abs() < math_commons::registry::TOLERANCE_FAST);
    }

    #[test]
    #[verified_engine::verified]
    fn test_multivariate_regression_near_collinear_eps_1e8() {
        let eps = 1e-8_f64;
        let x = DMatrix::from_row_slice(
            6,
            3,
            &[
                1.0,
                -1.0,
                -1.0 + eps,
                1.0,
                -0.5,
                -0.5 - eps,
                1.0,
                0.0,
                2.0 * eps,
                1.0,
                0.4,
                0.4 - eps,
                1.0,
                0.8,
                0.8 + eps,
                1.0,
                1.2,
                1.2 - 2.0 * eps,
            ],
        );
        let beta_true = DVector::from_column_slice(&[1.5, -0.8, 0.4]);
        let y = &x * &beta_true;
        let est = multivariate_linear_regression(&x, &y).expect("QR least-squares solution");
        assert!(
            (est[2] - 0.4).abs() <= 2e-8,
            "Expected beta_2 within 2e-8 of 0.4, got {}",
            est[2]
        );
    }
}
