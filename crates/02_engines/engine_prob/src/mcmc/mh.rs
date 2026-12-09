// [cite:engine_prob]
//! Zero-allocation `#![no_std]` Random-Walk Metropolis-Hastings (`RandomWalkMh`) sampler.

use crate::error::ProbError;
use libm::log;
use math_commons::math_kernel::types::{sample_open_unit, sample_standard_normal};
use math_rng::OxidizeRng;

/// Configuration for [`RandomWalkMh`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MhConfig {
    /// Isotropic Gaussian proposal standard deviation $\sigma > 0$.
    pub step_size: f64,
    /// Number of burn-in iterations discarded before recording samples.
    pub burn_in: usize,
    /// Thinning interval ($\ge 1$): record 1 sample every `thin` post-burn-in steps.
    pub thin: usize,
    /// Explicit deterministic seed for [`OxidizeRng`].
    pub seed: u64,
}

impl Default for MhConfig {
    fn default() -> Self {
        Self {
            step_size: 0.5,
            burn_in: 200,
            thin: 1,
            seed: 42,
        }
    }
}

/// Execution summary returned by [`RandomWalkMh::sample_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MhReport {
    /// Number of recorded samples written to the output buffer.
    pub samples_recorded: usize,
    /// Fraction of Metropolis proposals accepted across all steps.
    pub acceptance_rate: f64,
    /// Final log-density value at the end of the chain.
    pub final_log_density: f64,
}

/// Returns the minimum `f64` scratch buffer length required by [`RandomWalkMh::sample_into`]
/// for parameter dimension `dim` (`2 * dim`).
#[must_use]
pub const fn mh_scratch_len(dim: usize) -> usize {
    2 * dim
}

/// Zero-allocation Random-Walk Metropolis-Hastings sampler over caller-supplied buffers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandomWalkMh {
    config: MhConfig,
}

impl RandomWalkMh {
    /// Constructs a validated [`RandomWalkMh`] sampler.
    pub fn new(config: MhConfig) -> Result<Self, ProbError> {
        if !config.step_size.is_finite() || config.step_size <= 0.0 {
            return Err(ProbError::InvalidParameter {
                name: "step_size",
                value: config.step_size,
            });
        }
        if config.thin == 0 {
            return Err(ProbError::InvalidParameter {
                name: "thin",
                value: 0.0,
            });
        }
        Ok(Self { config })
    }

    /// Runs Random-Walk MH starting at `initial`, writing `n_samples` flattened parameter vectors
    /// into `samples_out` (length `>= n_samples * dim`) using `scratch` (length `>= 2 * dim`).
    ///
    /// Allocates **zero** heap memory during execution.
    pub fn sample_into<F>(
        &self,
        log_density: F,
        initial: &[f64],
        n_samples: usize,
        samples_out: &mut [f64],
        scratch: &mut [f64],
    ) -> Result<MhReport, ProbError>
    where
        F: Fn(&[f64]) -> f64,
    {
        let dim = initial.len();
        validate_mh_buffers(dim, n_samples, samples_out.len(), scratch.len())?;
        let (current, proposal) = scratch.split_at_mut(dim);
        let proposal = &mut proposal[..dim];
        current.copy_from_slice(initial);
        let mut cur_lp = log_density(current);
        if !cur_lp.is_finite() {
            return Err(ProbError::NumericalInstability {
                reason: "initial state has non-finite log-density",
            });
        }
        let mut rng = OxidizeRng::new(self.config.seed);
        let total_steps = self.config.burn_in + n_samples * self.config.thin;
        let mut accepted = 0_usize;
        let mut recorded = 0_usize;

        for step in 0..total_steps {
            for i in 0..dim {
                proposal[i] =
                    current[i] + self.config.step_size * sample_standard_normal::<f64, _>(&mut rng);
            }
            let prop_lp = log_density(proposal);
            if prop_lp.is_finite() && log(sample_open_unit::<f64, _>(&mut rng)) < prop_lp - cur_lp {
                current.copy_from_slice(proposal);
                cur_lp = prop_lp;
                accepted += 1;
            }
            if step >= self.config.burn_in
                && (step - self.config.burn_in).is_multiple_of(self.config.thin)
            {
                let start = recorded * dim;
                samples_out[start..start + dim].copy_from_slice(current);
                recorded += 1;
            }
        }
        let acceptance_rate = if total_steps > 0 {
            (accepted as f64) / (total_steps as f64)
        } else {
            0.0
        };
        Ok(MhReport {
            samples_recorded: recorded,
            acceptance_rate,
            final_log_density: cur_lp,
        })
    }
}

fn validate_mh_buffers(
    dim: usize,
    n_samples: usize,
    out_len: usize,
    scratch_len: usize,
) -> Result<(), ProbError> {
    if dim == 0 {
        return Err(ProbError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    let needed_out = n_samples.saturating_mul(dim);
    if out_len < needed_out {
        return Err(ProbError::InsufficientScratch {
            required: needed_out,
            available: out_len,
        });
    }
    let needed_scratch = mh_scratch_len(dim);
    if scratch_len < needed_scratch {
        return Err(ProbError::InsufficientScratch {
            required: needed_scratch,
            available: scratch_len,
        });
    }
    Ok(())
}
