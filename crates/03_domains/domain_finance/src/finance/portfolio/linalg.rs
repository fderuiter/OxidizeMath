//! Stack-allocated $16 \times 16$ Cholesky linear-algebra and portfolio-moment helpers,
//! delegating Cholesky factorization and triangular solves to [`engine_linalg`].

use super::{MAX_PORTFOLIO_ASSETS, PortfolioAllocation, PortfolioError, PortfolioSpec};
use engine_linalg::{cholesky_factor, cholesky_solve_factored};
use math_scalars::mat_idx;

const PIVOT_EPS: f64 = 1e-13;
const MAX_FLAT: usize = MAX_PORTFOLIO_ASSETS * MAX_PORTFOLIO_ASSETS;

pub(crate) fn cholesky_16(
    cov: &[[f64; MAX_PORTFOLIO_ASSETS]; MAX_PORTFOLIO_ASSETS],
    n: usize,
) -> Result<[[f64; MAX_PORTFOLIO_ASSETS]; MAX_PORTFOLIO_ASSETS], PortfolioError> {
    let mut flat_a = [0.0_f64; MAX_FLAT];
    let mut flat_l = [0.0_f64; MAX_FLAT];
    let mut scale = 0.0_f64;
    for (i, row) in cov.iter().enumerate().take(n) {
        if row[i].abs() > scale {
            scale = row[i].abs();
        }
        for (j, &val) in row.iter().enumerate().take(n) {
            flat_a[mat_idx(i, j, n)] = val;
        }
    }
    let diag_tol = (PIVOT_EPS * scale.max(1.0)).sqrt();
    let nn = n * n;
    cholesky_factor(&flat_a[..nn], &mut flat_l[..nn], n)
        .map_err(|_| PortfolioError::NotPositiveDefinite)?;
    let mut l = [[0.0_f64; MAX_PORTFOLIO_ASSETS]; MAX_PORTFOLIO_ASSETS];
    for i in 0..n {
        let diag = flat_l[mat_idx(i, i, n)];
        if !diag.is_finite() || diag <= diag_tol {
            return Err(PortfolioError::NotPositiveDefinite);
        }
        for j in 0..=i {
            l[i][j] = flat_l[mat_idx(i, j, n)];
        }
    }
    Ok(l)
}

pub(crate) fn cholesky_solve_16(
    l: &[[f64; MAX_PORTFOLIO_ASSETS]; MAX_PORTFOLIO_ASSETS],
    rhs: &[f64; MAX_PORTFOLIO_ASSETS],
    n: usize,
) -> [f64; MAX_PORTFOLIO_ASSETS] {
    let mut flat_l = [0.0_f64; MAX_FLAT];
    for i in 0..n {
        for j in 0..=i {
            flat_l[mat_idx(i, j, n)] = l[i][j];
        }
    }
    let mut x = [0.0_f64; MAX_PORTFOLIO_ASSETS];
    let _ = cholesky_solve_factored(&flat_l[..n * n], &rhs[..n], &mut x[..n], n);
    x
}

pub(crate) fn build_allocation(
    spec: &PortfolioSpec,
    weights: &[f64; MAX_PORTFOLIO_ASSETS],
    risk_free_rate: f64,
) -> PortfolioAllocation {
    let n = spec.asset_count;
    let mut exp_ret = 0.0_f64;
    let mut var = 0.0_f64;
    for i in 0..n {
        let wi = weights[i];
        exp_ret += wi * spec.expected_returns[i];
        let mut row_dot = 0.0_f64;
        for (&cov_ij, &wj) in spec.covariance[i][..n].iter().zip(&weights[..n]) {
            row_dot += cov_ij * wj;
        }
        var += wi * row_dot;
    }
    let clean_var = var.max(0.0);
    let vol = clean_var.sqrt();
    let sharpe = if vol > 1e-15 {
        (exp_ret - risk_free_rate) / vol
    } else {
        0.0
    };
    let mut clean_weights = [0.0_f64; MAX_PORTFOLIO_ASSETS];
    clean_weights[..n].copy_from_slice(&weights[..n]);
    PortfolioAllocation {
        asset_count: n,
        weights: clean_weights,
        expected_return: exp_ret,
        variance: clean_var,
        volatility: vol,
        sharpe_ratio: sharpe,
    }
}

pub(crate) fn build_allocation_from_slice(
    spec: &PortfolioSpec,
    weights: &[f64],
    risk_free_rate: f64,
) -> Result<PortfolioAllocation, PortfolioError> {
    if !risk_free_rate.is_finite() {
        return Err(PortfolioError::NonFiniteInput);
    }
    if weights.len() != spec.asset_count {
        return Err(PortfolioError::DimensionMismatch {
            expected: spec.asset_count,
            actual: weights.len(),
        });
    }
    let mut buf = [0.0_f64; MAX_PORTFOLIO_ASSETS];
    for (dst, &w) in buf.iter_mut().zip(weights.iter()) {
        if !w.is_finite() {
            return Err(PortfolioError::NonFiniteInput);
        }
        *dst = w;
    }
    Ok(build_allocation(spec, &buf, risk_free_rate))
}

// [cite:clinical_trials_statistics]
