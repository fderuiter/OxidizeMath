// [cite:engine_diffeq]
//! History-aware Ogata (1981) modified thinning solver for univariate and multivariate
//! self-exciting Hawkes point processes with exponential decay kernels.

use crate::error::DiffeqError;
use math_rng::RngScalar;
use math_scalars::ComplexField;
use rand_core::RngCore;

/// A single simulated arrival event from a multivariate Hawkes point process.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HawkesEvent {
    /// Arrival timestamp $t_k \in (0, T]$.
    pub time: f64,
    /// Zero-based event channel / dimension $i \in \{0, \dots, d-1\}$.
    pub dimension: usize,
}

/// Validated parameters for a $d$-dimensional exponential-kernel Hawkes process:
/// $$\lambda_i(t) = \mu_i + \sum_{j=1}^d \sum_{t_k^j < t} \alpha_{ij} e^{-\beta_{ij}(t - t_k^j)}.$$
///
/// Reference: Ogata (1981), *On Lewis' Simulation Method for Point Processes*,
/// *IEEE Trans. Inform. Theory* 27(1), 23–31; Bacry, Mastromatteo & Muzy (2015),
/// *Hawkes Processes in Finance*, arXiv:1502.04592.
///
/// # Stability
/// Subcriticality requires spectral radius $\rho(\mathbf{G}) < 1$ where $G_{ij} = \alpha_{ij}/\beta_{ij}$.
/// For $d = 1$, stationary expected arrival rate is $\mathbb{E}[\lambda] = \mu / (1 - \alpha/\beta)$.
///
/// # Domain of Validity
/// Requires $d \ge 1$, baseline rates $\mu_i > 0$ (or at least one positive), $\alpha_{ij} \ge 0$,
/// and strictly positive decay rates $\beta_{ij} > 0$, all stored row-major of length $d^2$.
#[derive(Debug, Clone, Copy)]
pub struct HawkesParams<'a> {
    dim: usize,
    mu: &'a [f64],
    alpha: &'a [f64],
    beta: &'a [f64],
}

impl<'a> HawkesParams<'a> {
    /// Validates and constructs borrowed [`HawkesParams`] for a `dim`-dimensional process.
    ///
    /// # Errors
    /// Returns [`DiffeqError::InvalidParameter`] or [`DiffeqError::BufferTooSmall`] if slices are
    /// mismatched or contain non-finite / out-of-domain entries.
    #[verified_engine::verified]
    pub fn try_new(mu: &'a [f64], alpha: &'a [f64], beta: &'a [f64]) -> Result<Self, DiffeqError> {
        let dim = mu.len();
        if dim == 0 {
            return Err(DiffeqError::InvalidParameter { parameter: "mu" });
        }
        let d2 = dim
            .checked_mul(dim)
            .ok_or(DiffeqError::InvalidParameter { parameter: "dim" })?;
        if alpha.len() != d2 {
            return Err(DiffeqError::BufferTooSmall {
                buffer: "alpha",
                required: d2,
                actual: alpha.len(),
            });
        }
        if beta.len() != d2 {
            return Err(DiffeqError::BufferTooSmall {
                buffer: "beta",
                required: d2,
                actual: beta.len(),
            });
        }
        let mut any_pos = false;
        for &m in mu {
            if !m.is_finite() || m < 0.0 {
                return Err(DiffeqError::InvalidParameter { parameter: "mu" });
            }
            if m > 0.0 {
                any_pos = true;
            }
        }
        if !any_pos {
            return Err(DiffeqError::InvalidParameter { parameter: "mu" });
        }
        for (&a, &b) in alpha.iter().zip(beta.iter()) {
            if !a.is_finite() || a < 0.0 {
                return Err(DiffeqError::InvalidParameter { parameter: "alpha" });
            }
            if !b.is_finite() || b <= 0.0 {
                return Err(DiffeqError::InvalidParameter { parameter: "beta" });
            }
        }
        Ok(Self {
            dim,
            mu,
            alpha,
            beta,
        })
    }

    /// Returns the number of Hawkes channels $d$.
    #[inline]
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// Computes the exact theoretical stationary rate $\mu / (1 - \alpha/\beta)$ for a 1D subcritical process.
    #[must_use]
    #[verified_engine::verified]
    pub fn univariate_stationary_rate(&self) -> Option<f64> {
        if self.dim != 1 {
            return None;
        }
        let branching = self.alpha[0] / self.beta[0];
        if branching >= 1.0 {
            return None;
        }
        Some(self.mu[0] / (1.0 - branching))
    }

    /// Computes the maximum row-sum branching norm $\max_i \sum_j (\alpha_{ij}/\beta_{ij})$.
    #[must_use]
    #[verified_engine::verified]
    pub fn max_branching_row_sum(&self) -> f64 {
        let mut max_sum = 0.0_f64;
        for i in 0..self.dim {
            let mut row = 0.0;
            for j in 0..self.dim {
                let idx = i * self.dim + j;
                row += self.alpha[idx] / self.beta[idx];
            }
            if row > max_sum {
                max_sum = row;
            }
        }
        max_sum
    }
}

/// Zero-allocation `#![no_std]` history-aware Ogata (1981) modified thinning solver.
///
/// Advances an exact recursive excitation matrix $R_{ij}(t) = \sum_{t_k^j < t} \alpha_{ij} e^{-\beta_{ij}(t - t_k^j)}$
/// across candidate inter-arrival times $\tau \sim \text{Exp}(\bar{\lambda})$, applying exact exponential
/// decay $R_{ij}(t+\tau) = R_{ij}(t) e^{-\beta_{ij}\tau}$ before the accept/reject thinning test.
///
/// Reference: Ogata (1981), DOI: `10.1109/TIT.1981.1056305`; Bacry et al. (2015), arXiv:1502.04592.
///
/// # Stability
/// Because $\lambda_i(t)$ is monotonically non-increasing between jumps for $\alpha_{ij} \ge 0, \beta_{ij} > 0$,
/// $\bar{\lambda} = \sum_i \lambda_i(t)$ is a tight, exact upper bound on $[t, t+\tau]$, eliminating the
/// frozen-propensity upward bias of static Gillespie SSA.
///
/// # Domain of Validity
/// Requires validated [`HawkesParams`], finite `horizon > 0`, and scratch slice of length $\ge d^2$.
#[derive(Debug, Clone, Copy, Default)]
pub struct OgataThinningSolver;

impl OgataThinningSolver {
    /// Minimum `f64` scratch slice length (`dim * dim`) required for excitation state $R_{ij}$.
    #[inline]
    #[must_use]
    pub const fn scratch_len(dim: usize) -> usize {
        dim * dim
    }

    /// Simulates a multivariate Hawkes process on `(0, horizon]` into `events_out` using zero heap allocations.
    ///
    /// Returns the number of accepted events written to `events_out` (stops cleanly if `events_out` fills).
    ///
    /// # Errors
    /// Returns [`DiffeqError::InvalidParameter`] if `horizon <= 0` or non-finite, or
    /// [`DiffeqError::BufferTooSmall`] if `excitation_scratch.len() < params.dim() * params.dim()`.
    #[verified_engine::verified]
    pub fn try_simulate_into<R: RngCore + ?Sized>(
        params: &HawkesParams<'_>,
        horizon: f64,
        rng: &mut R,
        excitation_scratch: &mut [f64],
        events_out: &mut [HawkesEvent],
    ) -> Result<usize, DiffeqError> {
        if !horizon.is_finite() || horizon <= 0.0 {
            return Err(DiffeqError::InvalidParameter {
                parameter: "horizon",
            });
        }
        let d = params.dim;
        let d2 = d * d;
        if excitation_scratch.len() < d2 {
            return Err(DiffeqError::BufferTooSmall {
                buffer: "excitation_scratch",
                required: d2,
                actual: excitation_scratch.len(),
            });
        }
        let r_mat = &mut excitation_scratch[..d2];
        r_mat.fill(0.0);

        let mut t = 0.0_f64;
        let mut count = 0usize;
        while t < horizon && count < events_out.len() {
            let lambda_bar = total_intensity(params, r_mat);
            if lambda_bar <= 0.0 || !lambda_bar.is_finite() {
                break;
            }
            let u_exp = f64::sample_open(rng);
            let tau = -ComplexField::ln(u_exp) / lambda_bar;
            t += tau;
            if t > horizon {
                break;
            }
            decay_excitations(r_mat, params.beta, tau);
            let u_accept = f64::sample_closed_open(rng) * lambda_bar;
            if let Some(dim_hit) = select_accepted_channel(params, r_mat, u_accept) {
                events_out[count] = HawkesEvent {
                    time: t,
                    dimension: dim_hit,
                };
                count += 1;
                apply_jump(r_mat, params.alpha, d, dim_hit);
            }
        }
        Ok(count)
    }
}

#[verified_engine::verified]
fn total_intensity(params: &HawkesParams<'_>, r_mat: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &m in params.mu {
        sum += m;
    }
    for &r in r_mat {
        sum += r;
    }
    sum
}

#[verified_engine::verified]
fn decay_excitations(r_mat: &mut [f64], beta: &[f64], tau: f64) {
    for (r, &b) in r_mat.iter_mut().zip(beta.iter()) {
        *r *= ComplexField::exp(-b * tau);
    }
}

#[verified_engine::verified]
fn select_accepted_channel(
    params: &HawkesParams<'_>,
    r_mat: &[f64],
    threshold: f64,
) -> Option<usize> {
    let d = params.dim;
    let mut cumulative = 0.0;
    for i in 0..d {
        let mut lambda_i = params.mu[i];
        let row_offset = i * d;
        for j in 0..d {
            lambda_i += r_mat[row_offset + j];
        }
        cumulative += lambda_i;
        if threshold < cumulative {
            return Some(i);
        }
    }
    None
}

#[verified_engine::verified]
fn apply_jump(r_mat: &mut [f64], alpha: &[f64], dim: usize, source_dim: usize) {
    for i in 0..dim {
        let idx = i * dim + source_dim;
        r_mat[idx] += alpha[idx];
    }
}

#[cfg(test)]
#[path = "ogata_tests.rs"]
mod tests;
