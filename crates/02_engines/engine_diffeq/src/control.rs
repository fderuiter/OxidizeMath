#![cfg_attr(any(), verified(opt_out = "no_std_engine"))]
// [cite:engine_diffeq]
//! Shared `#![no_std]` closed-loop plant telemetry and actuation-shaping primitives.

#[inline]
#[cfg(feature = "std")]
fn exp_f64(z: f64) -> f64 {
    z.exp()
}

#[inline]
#[cfg(not(feature = "std"))]
fn exp_f64(z: f64) -> f64 {
    let s = z / 16.0;
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    for k in 1..=10 {
        term *= s / (k as f64);
        sum += term;
    }
    let e2 = sum * sum;
    let e4 = e2 * e2;
    let e8 = e4 * e4;
    e8 * e8
}

/// Telemetry returned by a single zero-allocation closed-loop plant + EKF step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlantStepOutput {
    /// Elapsed plant simulation time.
    pub time: f64,
    /// Primary scalar output of the uncontrolled open-loop twin.
    pub uncontrolled_primary: f64,
    /// True primary scalar state of the controlled plant.
    pub controlled_primary: f64,
    /// Noisy scalar sensor measurement fed into the EKF.
    pub noisy_measurement: f64,
    /// EKF posterior primary estimate $\hat{y}$.
    pub ekf_primary: f64,
    /// EKF posterior `1-sigma` uncertainty on the primary state.
    pub ekf_primary_std: f64,
    /// True hidden/latent secondary coordinate for phase-portrait & verification diagnostics.
    pub true_latent: f64,
    /// EKF posterior hidden/latent coordinate estimate.
    pub ekf_latent: f64,
    /// EKF posterior `1-sigma` uncertainty on the latent coordinate.
    pub ekf_latent_std: f64,
    /// Applied physical control actuation (`Δρ`, throttle `u`, or oral dose `D`).
    pub actuation: f64,
    /// Scalar EKF measurement innovation $z_k - h(\hat{x}_{k|k-1})$.
    pub innovation: f64,
    /// Dense scalar step reward for GRPO / Q-learning.
    pub reward: f64,
    /// Tracking error metric (orbit tube distance, infected fraction, or `[MEC, MTC]` violation).
    pub tracking_metric: f64,
}

/// Smoothly maps a normalized policy command `raw_action` in `[-1.0, 1.0]` to a unilateral actuation fraction in `[0.0, 1.0]`.
#[must_use]
#[verified_engine::verified]
pub fn positive_control_fraction(raw_action: f64) -> f64 {
    let x = raw_action.clamp(-1.0, 1.0);
    let out = 1.0 / (1.0 + exp_f64(-3.2 * x + 1.4));
    debug_assert!((0.0..=1.0).contains(&out));
    out
}

/// Quantizes `val` linearly over `[min, max]` into `0..bins`.
#[must_use]
#[verified_engine::verified]
pub fn quantize_bin(val: f64, min: f64, max: f64, bins: usize) -> usize {
    if bins == 0 {
        return 0;
    }
    let span = (max - min).max(1.0e-9);
    let norm = ((val - min) / span).clamp(0.0, 0.999_999);
    let idx = (norm * bins as f64) as usize;
    debug_assert!(idx < bins);
    idx.min(bins - 1)
}
