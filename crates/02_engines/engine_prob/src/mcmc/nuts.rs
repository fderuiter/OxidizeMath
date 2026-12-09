// [cite:engine_prob]
//! Zero-allocation `#![no_std]` iterative No-U-Turn Sampler (`NUTS`) with binary trajectory
//! doubling and U-turn termination over preallocated scratch buffers.

use crate::error::ProbError;
use crate::mcmc::hmc::{LogDensityGrad, kinetic_energy, leapfrog_step};
use libm::exp;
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

/// Minimum `f64` scratch buffer length required by [`nuts_sample_into`] (`10 * dim`).
#[must_use]
pub const fn nuts_scratch_len(dim: usize) -> usize {
    10 * dim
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
    if scratch_len < nuts_scratch_len(dim) {
        return Err(ProbError::InsufficientScratch {
            required: nuts_scratch_len(dim),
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
}

impl<'a> NutsBuffers<'a> {
    fn from_scratch(scratch: &'a mut [f64], dim: usize) -> Self {
        let (q_cur, rest) = scratch.split_at_mut(dim);
        let (g_cur, rest) = rest.split_at_mut(dim);
        let (q_minus, rest) = rest.split_at_mut(dim);
        let (p_minus, rest) = rest.split_at_mut(dim);
        let (g_minus, rest) = rest.split_at_mut(dim);
        let (q_plus, rest) = rest.split_at_mut(dim);
        let (p_plus, rest) = rest.split_at_mut(dim);
        let (g_plus, rest) = rest.split_at_mut(dim);
        let (q_prop, g_prop) = rest.split_at_mut(dim);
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
            g_prop: &mut g_prop[..dim],
        }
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
    let mut lp_prop = *lp_cur;
    let mut weight_sum = 1.0_f64;
    let mut depth_reached = 0_usize;

    for depth in 0..config.max_tree_depth {
        depth_reached = depth + 1;
        let go_forward = sample_open_unit::<f64, _>(rng) >= 0.5;
        let dir = if go_forward { 1.0 } else { -1.0 };
        let (sub_weight, diverged) = expand_nuts_subtree(
            model,
            config,
            buf,
            go_forward,
            1_usize << depth,
            dir,
            h0,
            &mut lp_prop,
            rng,
        );
        if diverged {
            return (depth_reached, true);
        }
        if sub_weight > 0.0
            && sample_open_unit::<f64, _>(rng) < (sub_weight / (weight_sum + sub_weight))
        {
            buf.q_cur.copy_from_slice(buf.q_prop);
            buf.g_cur.copy_from_slice(buf.g_prop);
            *lp_cur = lp_prop;
        }
        weight_sum += sub_weight;
        if check_u_turn(buf.q_minus, buf.q_plus, buf.p_minus, buf.p_plus) {
            break;
        }
    }
    (depth_reached, false)
}

#[allow(clippy::too_many_arguments)]
fn expand_nuts_subtree<M: LogDensityGrad>(
    model: &M,
    config: NutsConfig,
    buf: &mut NutsBuffers<'_>,
    go_forward: bool,
    n_leap: usize,
    dir: f64,
    h0: f64,
    lp_prop: &mut f64,
    rng: &mut OxidizeRng,
) -> (f64, bool) {
    let (q_end, p_end, g_end) = if go_forward {
        (&mut *buf.q_plus, &mut *buf.p_plus, &mut *buf.g_plus)
    } else {
        (&mut *buf.q_minus, &mut *buf.p_minus, &mut *buf.g_minus)
    };
    let mut sub_weight = 0.0_f64;
    for _ in 0..n_leap {
        let Ok(lp) = leapfrog_step(model, q_end, p_end, g_end, dir * config.step_size) else {
            return (sub_weight, true);
        };
        let delta = (-lp + kinetic_energy(p_end)) - h0;
        if !delta.is_finite() || delta > config.max_delta_energy {
            return (sub_weight, true);
        }
        let w = exp((-delta).clamp(-700.0, 0.0));
        sub_weight += w;
        if sub_weight > 0.0 && sample_open_unit::<f64, _>(rng) < (w / sub_weight) {
            buf.q_prop.copy_from_slice(q_end);
            buf.g_prop.copy_from_slice(g_end);
            *lp_prop = lp;
        }
    }
    (sub_weight, false)
}

/// Runs zero-allocation iterative NUTS with multinomial trajectory weighting and U-turn
/// termination, writing `n_samples` flattened draws into `samples_out` using `scratch`
/// (length `>= 10 * dim`).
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
    let mut buf = NutsBuffers::from_scratch(scratch, dim);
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
