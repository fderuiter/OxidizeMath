//! Central finite-difference parameter perturbation, elasticity, and instruction-budget math.
// [cite:engine_opt]

/// Maximum synchronous instruction budget per pass for sensitivity finite-difference sweeps.
pub const MAX_SENSITIVITY_SYNC_INSTRUCTIONS: usize = 2_000_000;

/// Minimum ODE integration step count preserved when scaling sensitivity perturbations.
pub const MIN_SENSITIVITY_STEPS: usize = 32;

/// Elasticity threshold above which a parameter is flagged as high-sensitivity.
pub const HIGH_SENSITIVITY_ELASTICITY_THRESHOLD: f64 = 2.0;

/// Scalar output of a single central finite-difference parameter perturbation evaluation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerturbationEstimate {
    /// Central finite-difference partial derivative $\partial Y / \partial P$.
    pub partial_derivative: f64,
    /// Normalized elasticity $|(\partial Y / \partial P) \cdot (P / Y)|$.
    pub elasticity: f64,
    /// Whether `elasticity` exceeds [`HIGH_SENSITIVITY_ELASTICITY_THRESHOLD`].
    pub is_high_sensitivity: bool,
}

/// Normalizes floating-point values to canonical IEEE-754 bit patterns
/// (`-0.0` maps to `+0.0` and all `NaN` payloads map to a single quiet `NaN`).
#[must_use]
#[verified_engine::verified]
pub fn canonical_f64_bits(value: f64) -> u64 {
    if value == 0.0 {
        0.0_f64.to_bits()
    } else if value.is_nan() {
        f64::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

/// Computes the relative +/- 1% central-difference perturbation step $\delta$ for `p_val`.
#[must_use]
#[verified_engine::verified]
pub fn perturbation_delta(p_val: f64) -> f64 {
    let mag = p_val.abs();
    if mag > 1.0e-12 { 0.01 * mag } else { 0.01 }
}

/// Computes central finite-difference partial derivative $\partial Y / \partial P$ and normalized
/// elasticity $|(\partial Y / \partial P) \cdot (P / Y_0)|$ from perturbed evaluations $(y_+, y_-)$.
///
/// ## Mathematical Formulation
/// Given step $\delta > 0$, baseline output $y_0$, and symmetric evaluations $y_\pm = f(p \pm \delta)$:
/// $$\frac{\partial Y}{\partial P} \approx \frac{y_+ - y_-}{2\delta}, \qquad
/// E = \begin{cases}
/// \left|\frac{\partial Y}{\partial P} \frac{p}{y_0}\right| & |y_0| > 10^{-12} \land |p| > 10^{-12}, \\
/// \left|\frac{\partial Y}{\partial P} \frac{1}{y_0}\right| & |y_0| > 10^{-12} \land |p| \le 10^{-12}, \\
/// \left|\frac{\partial Y}{\partial P}\right| & \text{otherwise.}
/// \end{cases}$$
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(1)$ floating-point operations.
/// - **Space**: $\mathcal{O}(1)$ stack memory (zero heap allocations).
///
/// ## Error Bounds & Conditioning
/// Central differences achieve $\mathcal{O}(\delta^2)$ truncation error for $C^3$ responses;
/// non-finite results sanitize cleanly to `0.0`.
///
/// # Examples
/// ```rust
/// use engine_opt::sensitivity::{central_difference_estimate, perturbation_delta};
///
/// let p = 2.0_f64;
/// let d = perturbation_delta(p);
/// let est = central_difference_estimate(p, p * p, (p + d).powi(2), (p - d).powi(2), d);
/// assert!((est.partial_derivative - 4.0).abs() < 1e-10);
/// assert!((est.elasticity - 2.0).abs() < 1e-10);
/// ```
#[must_use]
#[verified_engine::verified]
pub fn central_difference_estimate(
    p_val: f64,
    y0: f64,
    y_plus: f64,
    y_minus: f64,
    delta: f64,
) -> PerturbationEstimate {
    let dy_dp = if delta > 0.0 {
        (y_plus - y_minus) / (2.0 * delta)
    } else {
        0.0
    };
    let elasticity = if y0.abs() > 1.0e-12 && p_val.abs() > 1.0e-12 {
        (dy_dp * p_val / y0).abs()
    } else if y0.abs() > 1.0e-12 {
        (dy_dp / y0).abs()
    } else {
        dy_dp.abs()
    };
    let dy_dp_clean = if dy_dp.is_finite() { dy_dp } else { 0.0 };
    let elasticity_clean = if elasticity.is_finite() {
        elasticity
    } else {
        0.0
    };
    PerturbationEstimate {
        partial_derivative: dy_dp_clean,
        elasticity: elasticity_clean,
        is_high_sensitivity: elasticity_clean > HIGH_SENSITIVITY_ELASTICITY_THRESHOLD,
    }
}

/// Returns the maximum number of parameters (`0`, `1`, or `2`) that may be perturbed per pass
/// given `inst_per_eval` without exceeding [`MAX_SENSITIVITY_SYNC_INSTRUCTIONS`].
#[must_use]
#[verified_engine::verified]
pub fn max_params_for_eval_cost(inst_per_eval: usize) -> usize {
    if inst_per_eval <= MAX_SENSITIVITY_SYNC_INSTRUCTIONS / 5 {
        2
    } else if inst_per_eval <= MAX_SENSITIVITY_SYNC_INSTRUCTIONS / 3 {
        1
    } else {
        0
    }
}

/// Scales `requested_steps` so a full sensitivity pass (`1 + 2 * min(param_count, 2)` runs)
/// stays within [`MAX_SENSITIVITY_SYNC_INSTRUCTIONS`], returning `(effective_steps, was_scaled)`.
#[must_use]
#[verified_engine::verified]
pub fn scale_steps_for_budget(
    param_count: usize,
    requested_steps: usize,
    stages_per_step: usize,
    inst_per_rhs: usize,
) -> (usize, bool) {
    if param_count == 0 || requested_steps <= MIN_SENSITIVITY_STEPS {
        return (requested_steps, false);
    }
    let batch_runs = 1 + 2 * param_count.min(2);
    let ops_per_step = batch_runs
        .saturating_mul(stages_per_step.max(1))
        .saturating_mul(inst_per_rhs.max(1));
    if requested_steps.saturating_mul(ops_per_step) <= MAX_SENSITIVITY_SYNC_INSTRUCTIONS {
        return (requested_steps, false);
    }
    let capped = (MAX_SENSITIVITY_SYNC_INSTRUCTIONS / ops_per_step.max(1))
        .clamp(MIN_SENSITIVITY_STEPS, requested_steps);
    (capped, capped < requested_steps)
}
