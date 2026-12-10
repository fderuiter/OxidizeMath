// [cite:engine_prob]
//! Zero-allocation `#![no_std]` Optimal Transport routines: exact 1D Wasserstein ($W_1$)
//! distance (`f64` and `f32`) and log-stabilized entropic Sinkhorn-Knopp optimal transport.

use crate::error::ProbError;
use libm::{exp, fabs, log};

/// Computes exact 1D Wasserstein-1 (Earth Mover's) distance between two pre-sorted equal-length
/// empirical sample slices `sorted_a` and `sorted_b`.
pub fn wasserstein_1d_sorted(sorted_a: &[f64], sorted_b: &[f64]) -> Result<f64, ProbError> {
    if sorted_a.len() != sorted_b.len() {
        return Err(ProbError::DimensionMismatch {
            expected: sorted_a.len(),
            actual: sorted_b.len(),
        });
    }
    if sorted_a.is_empty() {
        return Ok(0.0);
    }
    let mut sum = 0.0;
    for (&a, &b) in sorted_a.iter().zip(sorted_b.iter()) {
        sum += fabs(a - b);
    }
    Ok(sum / (sorted_a.len() as f64))
}

/// Computes exact 1D Wasserstein-1 distance between unsorted `a` and `b` using caller-supplied
/// scratch slices (`scratch_a.len() >= a.len()`, `scratch_b.len() >= b.len()`) with zero heap allocation.
pub fn wasserstein_1d_into(
    a: &[f64],
    b: &[f64],
    scratch_a: &mut [f64],
    scratch_b: &mut [f64],
) -> Result<f64, ProbError> {
    if a.len() != b.len() {
        return Err(ProbError::DimensionMismatch {
            expected: a.len(),
            actual: b.len(),
        });
    }
    let n = a.len();
    if n == 0 {
        return Ok(0.0);
    }
    if scratch_a.len() < n {
        return Err(ProbError::InsufficientScratch {
            required: n,
            available: scratch_a.len(),
        });
    }
    if scratch_b.len() < n {
        return Err(ProbError::InsufficientScratch {
            required: n,
            available: scratch_b.len(),
        });
    }
    scratch_a[..n].copy_from_slice(a);
    scratch_b[..n].copy_from_slice(b);
    heapsort_f64(&mut scratch_a[..n]);
    heapsort_f64(&mut scratch_b[..n]);
    wasserstein_1d_sorted(&scratch_a[..n], &scratch_b[..n])
}

/// Computes exact 1D Wasserstein-1 distance for `f32` empirical sample slices in-place
/// (sorting `buf_a` and `buf_b` in place) with zero heap allocation.
pub fn wasserstein_1d_f32_inplace(buf_a: &mut [f32], buf_b: &mut [f32]) -> Result<f32, ProbError> {
    if buf_a.len() != buf_b.len() {
        return Err(ProbError::DimensionMismatch {
            expected: buf_a.len(),
            actual: buf_b.len(),
        });
    }
    if buf_a.is_empty() {
        return Ok(0.0);
    }
    heapsort_f32(buf_a);
    heapsort_f32(buf_b);
    let mut sum = 0.0_f32;
    for (&a, &b) in buf_a.iter().zip(buf_b.iter()) {
        sum += (a - b).abs();
    }
    Ok(sum / (buf_a.len() as f32))
}

fn sift_down_f64(slice: &mut [f64], mut root: usize, end: usize) {
    loop {
        let child = 2 * root + 1;
        if child >= end {
            break;
        }
        let mut swap_idx = root;
        if slice[swap_idx].total_cmp(&slice[child]).is_lt() {
            swap_idx = child;
        }
        if child + 1 < end && slice[swap_idx].total_cmp(&slice[child + 1]).is_lt() {
            swap_idx = child + 1;
        }
        if swap_idx == root {
            break;
        }
        slice.swap(root, swap_idx);
        root = swap_idx;
    }
}

fn heapsort_f64(slice: &mut [f64]) {
    let n = slice.len();
    if n < 2 {
        return;
    }
    for start in (0..n / 2).rev() {
        sift_down_f64(slice, start, n);
    }
    for end in (1..n).rev() {
        slice.swap(0, end);
        sift_down_f64(slice, 0, end);
    }
}

fn sift_down_f32(slice: &mut [f32], mut root: usize, end: usize) {
    loop {
        let child = 2 * root + 1;
        if child >= end {
            break;
        }
        let mut swap_idx = root;
        if slice[swap_idx].total_cmp(&slice[child]).is_lt() {
            swap_idx = child;
        }
        if child + 1 < end && slice[swap_idx].total_cmp(&slice[child + 1]).is_lt() {
            swap_idx = child + 1;
        }
        if swap_idx == root {
            break;
        }
        slice.swap(root, swap_idx);
        root = swap_idx;
    }
}

fn heapsort_f32(slice: &mut [f32]) {
    let n = slice.len();
    if n < 2 {
        return;
    }
    for start in (0..n / 2).rev() {
        sift_down_f32(slice, start, n);
    }
    for end in (1..n).rev() {
        slice.swap(0, end);
        sift_down_f32(slice, 0, end);
    }
}

/// Configuration for log-stabilized entropic Sinkhorn-Knopp optimal transport.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SinkhornConfig {
    /// Entropic regularization strength $\varepsilon > 0$.
    pub reg: f64,
    /// Maximum Sinkhorn dual updates.
    pub max_iters: usize,
    /// Convergence tolerance on dual potential change ($\ell_\infty$).
    pub tol: f64,
}

impl Default for SinkhornConfig {
    fn default() -> Self {
        Self {
            reg: 0.05,
            max_iters: 200,
            tol: 1e-9,
        }
    }
}

/// Summary result returned by [`sinkhorn_ot_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SinkhornResult {
    /// Entropic-regularized transport cost $\langle P, C \rangle = \sum_{i,j} P_{ij} C_{ij}$.
    pub transport_cost: f64,
    /// Number of Sinkhorn iterations executed.
    pub iterations: usize,
    /// Whether the dual potential update converged below `tol`.
    pub converged: bool,
}

/// Minimum `f64` scratch buffer length required by [`sinkhorn_ot_into`] (`2 * (n + m)`).
#[must_use]
pub const fn sinkhorn_scratch_len(n: usize, m: usize) -> usize {
    2 * (n + m)
}

fn validate_simplex(w: &[f64]) -> Result<(), ProbError> {
    if w.is_empty() {
        return Err(ProbError::InvalidWeights {
            reason: "OT marginal must be non-empty",
        });
    }
    let mut sum = 0.0;
    for &x in w {
        if !x.is_finite() || x <= 0.0 {
            return Err(ProbError::InvalidWeights {
                reason: "OT marginal entries must be finite and strictly positive",
            });
        }
        sum += x;
    }
    if fabs(sum - 1.0) > 1e-6 {
        return Err(ProbError::InvalidWeights {
            reason: "OT marginal weights must sum to 1",
        });
    }
    Ok(())
}

/// Solves discrete entropic Optimal Transport between probability marginals `a` (len `n`) and `b`
/// (len `m`) with row-major cost matrix `cost` (len `n * m`), writing the transport plan into
/// `plan_out` (len `n * m`) using log-domain Sinkhorn updates and zero heap allocation.
///
/// Requires `scratch.len() >= sinkhorn_scratch_len(n, m)`.
pub fn sinkhorn_ot_into(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    config: SinkhornConfig,
    plan_out: &mut [f64],
    scratch: &mut [f64],
) -> Result<SinkhornResult, ProbError> {
    validate_sinkhorn_args(a, b, cost, config, plan_out.len(), scratch.len())?;
    let n = a.len();
    let m = b.len();
    let (f_pot, rest) = scratch.split_at_mut(n);
    let (g_pot, rest) = rest.split_at_mut(m);
    let (log_a, log_b) = rest.split_at_mut(n);
    let log_b = &mut log_b[..m];
    f_pot.fill(0.0);
    g_pot.fill(0.0);
    for i in 0..n {
        log_a[i] = log(a[i]);
    }
    for j in 0..m {
        log_b[j] = log(b[j]);
    }
    let inv_reg = 1.0 / config.reg;
    let (iterations, converged) =
        run_sinkhorn_loop(n, m, cost, log_a, log_b, f_pot, g_pot, inv_reg, config);

    let mut total_cost = 0.0;
    for (i, (cost_row, plan_row)) in cost
        .chunks_exact(m)
        .zip(plan_out.chunks_exact_mut(m))
        .enumerate()
    {
        for j in 0..m {
            let c_ij = cost_row[j];
            let p_ij = exp(f_pot[i] + g_pot[j] - c_ij * inv_reg);
            plan_row[j] = p_ij;
            total_cost += p_ij * c_ij;
        }
    }
    debug_assert!(total_cost.is_finite());
    Ok(SinkhornResult {
        transport_cost: total_cost,
        iterations,
        converged,
    })
}

#[verified_engine::verified]
#[allow(clippy::too_many_arguments)]
fn run_sinkhorn_loop(
    n: usize,
    m: usize,
    cost: &[f64],
    log_a: &[f64],
    log_b: &[f64],
    f_pot: &mut [f64],
    g_pot: &mut [f64],
    inv_reg: f64,
    config: SinkhornConfig,
) -> (usize, bool) {
    debug_assert_eq!(cost.len(), n * m);
    debug_assert_eq!(f_pot.len(), n);
    debug_assert_eq!(g_pot.len(), m);
    for iter in 0..config.max_iters {
        let mut max_diff = 0.0_f64;
        for (i, cost_row) in cost.chunks_exact(m).enumerate() {
            let mut max_v = f64::NEG_INFINITY;
            for j in 0..m {
                let v = g_pot[j] - cost_row[j] * inv_reg;
                if v > max_v {
                    max_v = v;
                }
            }
            let mut sum_exp = 0.0;
            for j in 0..m {
                sum_exp += exp(g_pot[j] - cost_row[j] * inv_reg - max_v);
            }
            let next_f = log_a[i] - (max_v + log(sum_exp));
            let diff = fabs(next_f - f_pot[i]);
            if diff > max_diff {
                max_diff = diff;
            }
            f_pot[i] = next_f;
        }
        for j in 0..m {
            let mut max_v = f64::NEG_INFINITY;
            for (i, cost_row) in cost.chunks_exact(m).enumerate() {
                let v = f_pot[i] - cost_row[j] * inv_reg;
                if v > max_v {
                    max_v = v;
                }
            }
            let mut sum_exp = 0.0;
            for (i, cost_row) in cost.chunks_exact(m).enumerate() {
                sum_exp += exp(f_pot[i] - cost_row[j] * inv_reg - max_v);
            }
            let next_g = log_b[j] - (max_v + log(sum_exp));
            let diff = fabs(next_g - g_pot[j]);
            if diff > max_diff {
                max_diff = diff;
            }
            g_pot[j] = next_g;
        }
        if max_diff < config.tol {
            return (iter + 1, true);
        }
    }
    (config.max_iters, false)
}

fn validate_sinkhorn_args(
    a: &[f64],
    b: &[f64],
    cost: &[f64],
    config: SinkhornConfig,
    plan_len: usize,
    scratch_len: usize,
) -> Result<(), ProbError> {
    validate_simplex(a)?;
    validate_simplex(b)?;
    if !config.reg.is_finite() || config.reg <= 0.0 {
        return Err(ProbError::InvalidParameter {
            name: "reg",
            value: config.reg,
        });
    }
    let nm = a.len().saturating_mul(b.len());
    if cost.len() != nm {
        return Err(ProbError::DimensionMismatch {
            expected: nm,
            actual: cost.len(),
        });
    }
    if plan_len < nm {
        return Err(ProbError::InsufficientScratch {
            required: nm,
            available: plan_len,
        });
    }
    let need = sinkhorn_scratch_len(a.len(), b.len());
    if scratch_len < need {
        return Err(ProbError::InsufficientScratch {
            required: need,
            available: scratch_len,
        });
    }
    Ok(())
}
