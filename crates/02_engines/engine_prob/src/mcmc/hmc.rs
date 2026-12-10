// [cite:engine_prob]
//! Zero-allocation `#![no_std]` leapfrog Hamiltonian Monte Carlo (`HMC`) sampler with
//! caller-supplied gradient trait [`LogDensityGrad`] and optional `engine_symbolic::ReverseTape` adapter.

use crate::error::ProbError;
use libm::log;
use math_commons::math_kernel::types::{sample_open_unit, sample_standard_normal};
use math_rng::OxidizeRng;

/// Evaluates an unnormalized log-density $\ln \pi(q)$ and its gradient $\nabla_q \ln \pi(q)$
/// into caller-supplied `grad_out` with zero heap allocation.
pub trait LogDensityGrad {
    /// Evaluates $\ln \pi(q)$ and writes $\nabla_q \ln \pi(q)$ into `grad_out`.
    fn log_density_and_grad(&self, q: &[f64], grad_out: &mut [f64]) -> Result<f64, ProbError>;
}

/// Configuration for [`hmc_sample_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HmcConfig {
    /// Symplectic leapfrog step size $\epsilon > 0$.
    pub step_size: f64,
    /// Number of leapfrog steps $L \ge 1$ per proposal.
    pub leapfrog_steps: usize,
    /// Burn-in iterations discarded before recording.
    pub burn_in: usize,
    /// Deterministic seed for [`OxidizeRng`].
    pub seed: u64,
}

impl Default for HmcConfig {
    fn default() -> Self {
        Self {
            step_size: 0.15,
            leapfrog_steps: 10,
            burn_in: 100,
            seed: 42,
        }
    }
}

/// Execution summary returned by [`hmc_sample_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HmcReport {
    /// Number of recorded samples written to `samples_out`.
    pub samples_recorded: usize,
    /// Metropolis acceptance rate over all HMC transitions.
    pub acceptance_rate: f64,
    /// Final log-density value.
    pub final_log_density: f64,
}

/// Minimum `f64` scratch buffer length required by [`hmc_sample_into`] (`5 * dim`).
#[must_use]
pub const fn hmc_scratch_len(dim: usize) -> usize {
    5 * dim
}

pub(crate) fn kinetic_energy(p: &[f64]) -> f64 {
    let mut k = 0.0;
    for &pi in p {
        k += pi * pi;
    }
    0.5 * k
}

/// Performs one symplectic leapfrog integration step updating `(q, p, grad)` in place.
pub(crate) fn leapfrog_step<M: LogDensityGrad>(
    model: &M,
    q: &mut [f64],
    p: &mut [f64],
    grad: &mut [f64],
    eps: f64,
) -> Result<f64, ProbError> {
    let half_eps = 0.5 * eps;
    for i in 0..q.len() {
        p[i] += half_eps * grad[i];
        q[i] += eps * p[i];
    }
    let lp = model.log_density_and_grad(q, grad)?;
    for i in 0..q.len() {
        p[i] += half_eps * grad[i];
    }
    Ok(lp)
}

fn run_leapfrog_trajectory<M: LogDensityGrad>(
    model: &M,
    q_prop: &mut [f64],
    p_buf: &mut [f64],
    g_prop: &mut [f64],
    config: HmcConfig,
    initial_lp: f64,
) -> Option<f64> {
    let mut lp_prop = initial_lp;
    for _ in 0..config.leapfrog_steps {
        match leapfrog_step(model, q_prop, p_buf, g_prop, config.step_size) {
            Ok(lp) if lp.is_finite() => lp_prop = lp,
            _ => return None,
        }
    }
    Some(lp_prop)
}

/// Runs zero-allocation leapfrog HMC starting from `initial`, writing `n_samples` flattened states
/// into `samples_out` (length `>= n_samples * dim`) using `scratch` (length `>= 5 * dim`).
pub fn hmc_sample_into<M: LogDensityGrad>(
    model: &M,
    config: HmcConfig,
    initial: &[f64],
    n_samples: usize,
    samples_out: &mut [f64],
    scratch: &mut [f64],
) -> Result<HmcReport, ProbError> {
    validate_hmc_args(
        config,
        initial.len(),
        n_samples,
        samples_out.len(),
        scratch.len(),
    )?;
    let dim = initial.len();
    let (q_cur, rest) = scratch.split_at_mut(dim);
    let (g_cur, rest) = rest.split_at_mut(dim);
    let (q_prop, rest) = rest.split_at_mut(dim);
    let (g_prop, p_buf) = rest.split_at_mut(dim);
    let p_buf = &mut p_buf[..dim];

    q_cur.copy_from_slice(initial);
    let mut lp_cur = model.log_density_and_grad(q_cur, g_cur)?;
    if !lp_cur.is_finite() {
        return Err(ProbError::NumericalInstability {
            reason: "initial HMC state has non-finite log-density",
        });
    }

    let mut rng = OxidizeRng::new(config.seed);
    let total_steps = config.burn_in + n_samples;
    let mut accepted = 0_usize;

    for step in 0..total_steps {
        for pi in p_buf.iter_mut() {
            *pi = sample_standard_normal::<f64, _>(&mut rng);
        }
        let k_cur = kinetic_energy(p_buf);
        q_prop.copy_from_slice(q_cur);
        g_prop.copy_from_slice(g_cur);
        if let Some(lp_prop) = run_leapfrog_trajectory(model, q_prop, p_buf, g_prop, config, lp_cur)
        {
            let log_alpha = (lp_prop - kinetic_energy(p_buf)) - (lp_cur - k_cur);
            if log(sample_open_unit::<f64, _>(&mut rng)) < log_alpha {
                q_cur.copy_from_slice(q_prop);
                g_cur.copy_from_slice(g_prop);
                lp_cur = lp_prop;
                accepted += 1;
            }
        }
        if step >= config.burn_in {
            let idx = (step - config.burn_in) * dim;
            samples_out[idx..idx + dim].copy_from_slice(q_cur);
        }
    }
    let acceptance_rate = if total_steps > 0 {
        (accepted as f64) / (total_steps as f64)
    } else {
        0.0
    };
    Ok(HmcReport {
        samples_recorded: n_samples,
        acceptance_rate,
        final_log_density: lp_cur,
    })
}

fn validate_hmc_args(
    config: HmcConfig,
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
    if config.leapfrog_steps == 0 {
        return Err(ProbError::InvalidParameter {
            name: "leapfrog_steps",
            value: 0.0,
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
    if scratch_len < hmc_scratch_len(dim) {
        return Err(ProbError::InsufficientScratch {
            required: hmc_scratch_len(dim),
            available: scratch_len,
        });
    }
    Ok(())
}

/// Reverse-mode AD log-density adapter powered by `engine_symbolic::ReverseTape` (enabled with
/// the `symbolic` feature), computing exact gradients over a caller-provided [`ByteArena`] buffer.
#[cfg(feature = "symbolic")]
pub struct TapeLogDensity<'a, F> {
    arena_bytes: core::cell::RefCell<&'a mut [u8]>,
    cap: engine_symbolic::TapeCapacity,
    build_log_density: F,
}

#[cfg(feature = "symbolic")]
impl<'a, F> TapeLogDensity<'a, F>
where
    F: Fn(
        &mut engine_symbolic::ReverseTape<'_, f64>,
        &[engine_symbolic::TapeVar],
    ) -> Result<engine_symbolic::TapeVar, engine_symbolic::SymbolicError>,
{
    /// Constructs a zero-allocation Wengert tape log-density adapter backed by `arena_bytes`.
    pub fn new(
        arena_bytes: &'a mut [u8],
        cap: engine_symbolic::TapeCapacity,
        build_log_density: F,
    ) -> Self {
        Self {
            arena_bytes: core::cell::RefCell::new(arena_bytes),
            cap,
            build_log_density,
        }
    }
}

#[cfg(feature = "symbolic")]
impl<F> LogDensityGrad for TapeLogDensity<'_, F>
where
    F: Fn(
        &mut engine_symbolic::ReverseTape<'_, f64>,
        &[engine_symbolic::TapeVar],
    ) -> Result<engine_symbolic::TapeVar, engine_symbolic::SymbolicError>,
{
    fn log_density_and_grad(&self, q: &[f64], grad_out: &mut [f64]) -> Result<f64, ProbError> {
        const MAX_TAPE_DIM: usize = 32;
        if q.len() != grad_out.len() || q.len() > MAX_TAPE_DIM {
            return Err(ProbError::DimensionMismatch {
                expected: q.len().min(MAX_TAPE_DIM),
                actual: grad_out.len(),
            });
        }
        let mut bytes = self.arena_bytes.borrow_mut();
        let avail = bytes.len();
        let mut arena = math_memory::ByteArena::new(*bytes);
        let mut tape =
            engine_symbolic::ReverseTape::<f64>::new(&mut arena, self.cap).map_err(|_| {
                ProbError::InsufficientScratch {
                    required: engine_symbolic::tape_workspace_bytes::<f64>(self.cap),
                    available: avail,
                }
            })?;
        let mut vars = [engine_symbolic::TapeVar(0); MAX_TAPE_DIM];
        for (i, &val) in q.iter().enumerate() {
            vars[i] = tape
                .push_input(val)
                .map_err(|_| ProbError::NumericalInstability {
                    reason: "tape input capacity exceeded",
                })?;
        }
        let out_var = (self.build_log_density)(&mut tape, &vars[..q.len()]).map_err(|_| {
            ProbError::NumericalInstability {
                reason: "symbolic tape evaluation failed",
            }
        })?;
        let val = tape
            .value(out_var)
            .map_err(|_| ProbError::NumericalInstability {
                reason: "failed to read tape output value",
            })?;
        tape.backward(out_var)
            .map_err(|_| ProbError::NumericalInstability {
                reason: "symbolic tape reverse pass failed",
            })?;
        for i in 0..q.len() {
            grad_out[i] = tape
                .grad(vars[i])
                .map_err(|_| ProbError::NumericalInstability {
                    reason: "failed to read tape gradient",
                })?;
        }
        Ok(val)
    }
}
