// [cite:engine_prob]
//! Zero-allocation `#![no_std]` iterative No-U-Turn Sampler (`NUTS`) with binary trajectory
//! doubling and U-turn termination over preallocated scratch buffers.

use crate::error::ProbError;
use crate::mcmc::hmc::{LogDensityGrad, kinetic_energy, leapfrog_step};
use libm::{exp, log1p};
use math_commons::math_kernel::types::{sample_open_unit, sample_standard_normal};
use math_rng::OxidizeRng;

/// Configuration for [`nuts_sample_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NutsConfig {
    /// Symplectic leapfrog step size $\epsilon > 0$.
    pub step_size: f64,
    /// Maximum binary tree doubling depth ($\le 10$).
    pub max_tree_depth: usize,
    /// Maximum Hamiltonian divergence energy threshold $\Delta_{\max}$ (typically `1000.0`).
    pub max_delta_energy: f64,
    /// Burn-in iterations discarded before recording.
    pub burn_in: usize,
    /// Deterministic seed for [`OxidizeRng`].
    pub seed: u64,
}

impl Default for NutsConfig {
    fn default() -> Self {
        Self {
            step_size: 0.15,
            max_tree_depth: 5,
            max_delta_energy: 1000.0,
            burn_in: 100,
            seed: 42,
        }
    }
}

/// Execution summary returned by [`nuts_sample_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NutsReport {
    /// Number of recorded samples written to `samples_out`.
    pub samples_recorded: usize,
    /// Number of divergent transitions encountered.
    pub divergences: usize,
    /// Mean trajectory tree depth across all transitions.
    pub mean_tree_depth: f64,
    /// Final log-density value.
    pub final_log_density: f64,
}

/// Minimum `f64` scratch buffer length required by [`nuts_sample_into`] for any valid
/// `max_tree_depth <= 10` (`28 * dim`).
#[must_use]
pub const fn nuts_scratch_len(dim: usize) -> usize {
    28 * dim
}

const fn required_nuts_scratch(dim: usize, max_tree_depth: usize) -> usize {
    dim.saturating_mul(10 + 2 * (max_tree_depth - 1))
}

fn log_sum_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi + log1p(exp(lo - hi))
}

fn check_u_turn(q_minus: &[f64], q_plus: &[f64], p_minus: &[f64], p_plus: &[f64]) -> bool {
    let mut dot_minus = 0.0;
    let mut dot_plus = 0.0;
    for i in 0..q_minus.len() {
        let dq = q_plus[i] - q_minus[i];
        dot_minus += dq * p_minus[i];
        dot_plus += dq * p_plus[i];
    }
    dot_minus < 0.0 || dot_plus < 0.0
}

fn validate_nuts_args(
    config: NutsConfig,
    dim: usize,
    n_samples: usize,
    out_len: usize,
    scratch_len: usize,
) -> Result<(), ProbError> {
    if !config.step_size.is_finite() || config.step_size <= 0.0 {
        return Err(ProbError::InvalidParameter {
            name: "step_size",
            value: config.step_size,
        });
    }
    if config.max_tree_depth == 0 || config.max_tree_depth > 10 {
        return Err(ProbError::InvalidParameter {
            name: "max_tree_depth",
            value: config.max_tree_depth as f64,
        });
    }
    if !config.max_delta_energy.is_finite() || config.max_delta_energy <= 0.0 {
        return Err(ProbError::InvalidParameter {
            name: "max_delta_energy",
            value: config.max_delta_energy,
        });
    }
    if dim == 0 {
        return Err(ProbError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    if out_len < n_samples.saturating_mul(dim) {
        return Err(ProbError::InsufficientScratch {
            required: n_samples.saturating_mul(dim),
            available: out_len,
        });
    }
    let req_scratch = required_nuts_scratch(dim, config.max_tree_depth);
    if scratch_len < req_scratch {
        return Err(ProbError::InsufficientScratch {
            required: req_scratch,
            available: scratch_len,
        });
    }
    Ok(())
}

struct NutsBuffers<'a> {
    q_cur: &'a mut [f64],
    g_cur: &'a mut [f64],
    q_minus: &'a mut [f64],
    p_minus: &'a mut [f64],
    g_minus: &'a mut [f64],
    q_plus: &'a mut [f64],
    p_plus: &'a mut [f64],
    g_plus: &'a mut [f64],
    q_prop: &'a mut [f64],
    g_prop: &'a mut [f64],
    ckpt_q: &'a mut [f64],
    ckpt_p: &'a mut [f64],
}

impl<'a> NutsBuffers<'a> {
    fn from_scratch(scratch: &'a mut [f64], dim: usize, max_tree_depth: usize) -> Self {
        let (q_cur, rest) = scratch.split_at_mut(dim);
        let (g_cur, rest) = rest.split_at_mut(dim);
        let (q_minus, rest) = rest.split_at_mut(dim);
        let (p_minus, rest) = rest.split_at_mut(dim);
        let (g_minus, rest) = rest.split_at_mut(dim);
        let (q_plus, rest) = rest.split_at_mut(dim);
        let (p_plus, rest) = rest.split_at_mut(dim);
        let (g_plus, rest) = rest.split_at_mut(dim);
        let (q_prop, rest) = rest.split_at_mut(dim);
        let (g_prop, rest) = rest.split_at_mut(dim);
        let ckpt_len = (max_tree_depth - 1) * dim;
        let (ckpt_q, rest) = rest.split_at_mut(ckpt_len);
        Self {
            q_cur,
            g_cur,
            q_minus,
            p_minus,
            g_minus,
            q_plus,
            p_plus,
            g_plus,
            q_prop,
            g_prop,
            ckpt_q,
            ckpt_p: &mut rest[..ckpt_len],
        }
    }
}

struct SubtreeOutcome {
    log_weight: f64,
    lp_prop: f64,
    diverged: bool,
    u_turn: bool,
}

impl SubtreeOutcome {
    const fn new(log_weight: f64, lp_prop: f64, diverged: bool, u_turn: bool) -> Self {
        Self {
            log_weight,
            lp_prop,
            diverged,
            u_turn,
        }
    }
}

fn check_subtree_checkpoints(
    ckpt_q: &[f64],
    ckpt_p: &[f64],
    stack_len: &mut usize,
    step: usize,
    q_end: &[f64],
    p_end: &[f64],
    go_forward: bool,
) -> bool {
    let dim = q_end.len();
    let checks = step.trailing_ones() as usize;
    for k in 0..checks {
        let off = (*stack_len - 1 - k) * dim;
        let cq = &ckpt_q[off..off + dim];
        let cp = &ckpt_p[off..off + dim];
        let turned = if go_forward {
            check_u_turn(cq, q_end, cp, p_end)
        } else {
            check_u_turn(q_end, cq, p_end, cp)
        };
        if turned {
            return true;
        }
    }
    *stack_len -= checks - 1;
    false
}

fn update_subtree_checkpoints(
    ckpt_q: &mut [f64],
    ckpt_p: &mut [f64],
    stack_len: &mut usize,
    step: usize,
    q_end: &[f64],
    p_end: &[f64],
    go_forward: bool,
) -> bool {
    if step & 1 == 0 {
        let dim = q_end.len();
        let off = *stack_len * dim;
        ckpt_q[off..off + dim].copy_from_slice(q_end);
        ckpt_p[off..off + dim].copy_from_slice(p_end);
        *stack_len += 1;
        false
    } else {
        check_subtree_checkpoints(ckpt_q, ckpt_p, stack_len, step, q_end, p_end, go_forward)
    }
}

fn nuts_transition<M: LogDensityGrad>(
    model: &M,
    config: NutsConfig,
    buf: &mut NutsBuffers<'_>,
    lp_cur: &mut f64,
    rng: &mut OxidizeRng,
) -> (usize, bool) {
    for i in 0..buf.q_cur.len() {
        let p0 = sample_standard_normal::<f64, _>(rng);
        buf.p_minus[i] = p0;
        buf.p_plus[i] = p0;
    }
    buf.q_minus.copy_from_slice(buf.q_cur);
    buf.q_plus.copy_from_slice(buf.q_cur);
    buf.g_minus.copy_from_slice(buf.g_cur);
    buf.g_plus.copy_from_slice(buf.g_cur);
    buf.q_prop.copy_from_slice(buf.q_cur);
    buf.g_prop.copy_from_slice(buf.g_cur);
    let h0 = -*lp_cur + kinetic_energy(buf.p_minus);
    let mut log_weight_sum = 0.0_f64;
    let mut depth_reached = 0_usize;

    for depth in 0..config.max_tree_depth {
        depth_reached = depth + 1;
        let go_forward = sample_open_unit::<f64, _>(rng) >= 0.5;
        let sub = expand_nuts_subtree(model, config, buf, go_forward, 1_usize << depth, h0, rng);
        if sub.diverged {
            return (depth_reached, true);
        }
        if sub.u_turn {
            break;
        }
        let new_log_weight_sum = log_sum_exp(log_weight_sum, sub.log_weight);
        if sample_open_unit::<f64, _>(rng) < exp(sub.log_weight - new_log_weight_sum) {
            buf.q_cur.copy_from_slice(buf.q_prop);
            buf.g_cur.copy_from_slice(buf.g_prop);
            *lp_cur = sub.lp_prop;
        }
        log_weight_sum = new_log_weight_sum;
        if check_u_turn(buf.q_minus, buf.q_plus, buf.p_minus, buf.p_plus) {
            break;
        }
    }
    (depth_reached, false)
}

fn expand_nuts_subtree<M: LogDensityGrad>(
    model: &M,
    config: NutsConfig,
    buf: &mut NutsBuffers<'_>,
    go_forward: bool,
    n_leap: usize,
    h0: f64,
    rng: &mut OxidizeRng,
) -> SubtreeOutcome {
    let dir = if go_forward { 1.0 } else { -1.0 };
    let (q_end, p_end, g_end) = if go_forward {
        (&mut *buf.q_plus, &mut *buf.p_plus, &mut *buf.g_plus)
    } else {
        (&mut *buf.q_minus, &mut *buf.p_minus, &mut *buf.g_minus)
    };
    let mut sub_log_weight = f64::NEG_INFINITY;
    let mut lp_prop = f64::NEG_INFINITY;
    let mut stack_len = 0_usize;

    for step in 0..n_leap {
        let Ok(lp) = leapfrog_step(model, q_end, p_end, g_end, dir * config.step_size) else {
            return SubtreeOutcome::new(sub_log_weight, lp_prop, true, false);
        };
        let delta = (-lp + kinetic_energy(p_end)) - h0;
        if !delta.is_finite() || delta > config.max_delta_energy {
            return SubtreeOutcome::new(sub_log_weight, lp_prop, true, false);
        }
        let log_w = -delta;
        let new_sub_log_weight = log_sum_exp(sub_log_weight, log_w);
        if sample_open_unit::<f64, _>(rng) < exp(log_w - new_sub_log_weight) {
            buf.q_prop.copy_from_slice(q_end);
            buf.g_prop.copy_from_slice(g_end);
            lp_prop = lp;
        }
        sub_log_weight = new_sub_log_weight;

        if n_leap > 1
            && update_subtree_checkpoints(
                buf.ckpt_q,
                buf.ckpt_p,
                &mut stack_len,
                step,
                q_end,
                p_end,
                go_forward,
            )
        {
            return SubtreeOutcome::new(sub_log_weight, lp_prop, false, true);
        }
    }
    SubtreeOutcome::new(sub_log_weight, lp_prop, false, false)
}

/// Runs zero-allocation iterative NUTS with multinomial trajectory weighting and U-turn
/// termination, writing `n_samples` flattened draws into `samples_out` using `scratch`
/// (length `>= (10 + 2 * (config.max_tree_depth - 1)) * dim`, or `>= nuts_scratch_len(dim)`).
pub fn nuts_sample_into<M: LogDensityGrad>(
    model: &M,
    config: NutsConfig,
    initial: &[f64],
    n_samples: usize,
    samples_out: &mut [f64],
    scratch: &mut [f64],
) -> Result<NutsReport, ProbError> {
    let dim = initial.len();
    validate_nuts_args(config, dim, n_samples, samples_out.len(), scratch.len())?;
    let mut buf = NutsBuffers::from_scratch(scratch, dim, config.max_tree_depth);
    buf.q_cur.copy_from_slice(initial);
    let mut lp_cur = model.log_density_and_grad(buf.q_cur, buf.g_cur)?;
    if !lp_cur.is_finite() {
        return Err(ProbError::NumericalInstability {
            reason: "initial NUTS state has non-finite log-density",
        });
    }
    let mut rng = OxidizeRng::new(config.seed);
    let total_steps = config.burn_in + n_samples;
    let mut divergences = 0_usize;
    let mut total_depth = 0_usize;

    for step in 0..total_steps {
        let (depth, diverged) = nuts_transition(model, config, &mut buf, &mut lp_cur, &mut rng);
        total_depth += depth;
        if diverged {
            divergences += 1;
        }
        if step >= config.burn_in {
            let idx = (step - config.burn_in) * dim;
            samples_out[idx..idx + dim].copy_from_slice(buf.q_cur);
        }
    }
    Ok(NutsReport {
        samples_recorded: n_samples,
        divergences,
        mean_tree_depth: if total_steps > 0 {
            (total_depth as f64) / (total_steps as f64)
        } else {
            0.0
        },
        final_log_density: lp_cur,
    })
}
