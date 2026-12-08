use super::parameters::PKParameters;
use super::traits::PharmacokineticModel;
use crate::error::PharmacokineticsError;
use pure_math::pure_math::analysis::roots::NewtonRaphson;

/// One-compartment extravascular pharmacokinetic model governed by the Bateman equation.
///
/// $$
/// C(t) = \frac{F D k_a}{V(k_a - k_e)}\left(e^{-k_e t} - e^{-k_a t}\right), \qquad C_{k_a = k_e}(t) = \frac{F D k_a t}{V}e^{-k_a t}
/// $$
///
/// Reference: Bateman (1910), DOI: 10.1017/S0305004100019988;
/// [`docs/math_specs/domain_medicine.md`](../../../../../../docs/math_specs/domain_medicine.md).
///
/// # Stability
/// Switches smoothly to the secular confluent limit $(F D k_a t / V)e^{-k_a t}$ whenever
/// $|k_a - k_e| < \text{TOLERANCE\_STANDARD}$, eliminating catastrophic cancellation near $k_a = k_e$.
///
/// # Domain of Validity
/// Valid for $t \ge 0$ (returning $0$ for $t < 0$) and validated [`PKParameters`] with $V > 0$, $k_a > 0$, $k_e > 0$.
#[derive(Debug, Clone, Copy)]
pub struct BatemanModel {
    /// Validated one-compartment ADME parameter set $(F, D, k_a, k_e, V)$.
    pub params: PKParameters,
}

impl BatemanModel {
    /// Creates a new Bateman model with the given parameters.
    #[verified_engine::verified]
    pub fn new(params: PKParameters) -> Self {
        debug_assert!(params.d() >= 0.0);
        debug_assert!(params.v() > 0.0);
        Self { params }
    }

    /// Returns a copy of this Bateman model with its dose updated via [`PKParameters::with_dose`].
    #[verified_engine::verified]
    pub fn with_dose(&self, dose_mg: f64) -> Result<Self, PharmacokineticsError> {
        let updated = self.params.with_dose(dose_mg)?;
        debug_assert!(updated.d() >= 0.0);
        debug_assert_eq!(updated.v(), self.params.v());
        Ok(Self { params: updated })
    }
}

impl PharmacokineticModel for BatemanModel {
    #[verified_engine::verified]
    fn concentration(&self, t: f64) -> f64 {
        if t < 0.0 {
            return 0.0;
        }

        let f = self.params.f();
        let d = self.params.d();
        let ka = self.params.ka();
        let ke = self.params.ke();
        let v = self.params.v();

        // Handle the case where ka is very close to ke
        if (ka - ke).abs() < math_commons::registry::TOLERANCE_STANDARD {
            // Special case for ka = ke
            return (f * d * ka * t / v) * (-ka * t).exp();
        }

        let factor = f * d * ka / (v * (ka - ke));
        let conc = factor * ((-ke * t).exp() - (-ka * t).exp());
        debug_assert!(conc.is_finite());
        conc
    }
}

/// Calculates the elimination half-life from the elimination rate constant.
#[verified_engine::verified]
pub fn half_life(ke: f64) -> f64 {
    if ke <= 0.0 {
        return f64::INFINITY;
    }
    let t_half = std::f64::consts::LN_2 / ke;
    debug_assert!(t_half > 0.0 && t_half.is_finite());
    t_half
}

/// Calculates the time to maximum concentration (T_max).
#[verified_engine::verified]
pub fn t_max(ka: f64, ke: f64) -> f64 {
    if ka <= 0.0 || ke <= 0.0 {
        return 0.0; // Invalid input, though PKParameters prevents this.
    }
    let peak = if (ka - ke).abs() < math_commons::registry::TOLERANCE_STANDARD {
        1.0 / ke
    } else {
        (ka.ln() - ke.ln()) / (ka - ke)
    };
    debug_assert!(peak > 0.0 && peak.is_finite());
    peak
}

/// Solves for the absorption rate constant $k_a$ given target $T_{\max}$ and elimination rate $k_e$.
///
/// Uses Newton-Raphson iteration on $T_{\max}(k_a) - T_{\text{target}} = \frac{\ln k_a - \ln k_e}{k_a - k_e} - T_{\text{target}} = 0$.
///
/// Reference: Bateman (1910), DOI: 10.1017/S0305004100019988;
/// [`docs/math_specs/domain_medicine.md`](../../../../../../docs/math_specs/domain_medicine.md).
///
/// # Stability
/// Uses the analytic removable-singularity derivative $-1 / (2 k_e^2)$ when $|k_a - k_e|$ falls below
/// `TOLERANCE_STANDARD` and clamps non-positive `initial_guess` values to $2 k_e$.
///
/// # Domain of Validity
/// Requires $T_{\text{target}} > 0$ and $k_e > 0$; returns [`PharmacokineticsError::InvalidParameter`] otherwise.
#[verified_engine::verified]
pub fn solve_ka(
    t_max_target: f64,
    ke: f64,
    initial_guess: f64,
    max_iter: usize,
    tolerance: f64,
) -> Result<f64, PharmacokineticsError> {
    if t_max_target <= 0.0 || ke <= 0.0 {
        return Err(PharmacokineticsError::InvalidParameter(
            "Target T_max and ke must be positive".into(),
        ));
    }

    let solver = NewtonRaphson::new(max_iter, tolerance);

    // Objective function: f(ka) = t_max(ka, ke) - t_max_target
    let f = |ka: f64| -> f64 { t_max(ka, ke) - t_max_target };

    // Derivative: f'(ka) = d(t_max)/d(ka)
    let f_prime = |ka: f64| -> f64 {
        if (ka - ke).abs() < math_commons::registry::TOLERANCE_STANDARD {
            // Limit as ka -> ke is -1 / (2 * ke^2)
            -1.0 / (2.0 * ke * ke)
        } else {
            ((ka - ke) / ka - (ka.ln() - ke.ln())) / (ka - ke).powi(2)
        }
    };

    // Handle initial guess <= 0
    let guess = if initial_guess <= 0.0 {
        ke * 2.0
    } else {
        initial_guess
    };
    debug_assert!(guess > 0.0);

    // The find_root_with_derivative method might return AnalysisError
    solver
        .find_root_with_derivative(f, f_prime, guess)
        .map_err(PharmacokineticsError::AnalysisError)
}

/// Calibrates `(ka, ke)` in $\text{h}^{-1}$ from target $T_{\max}$ (hours) and elimination half-life $t_{1/2}$ (hours).
///
/// Selects a convex monotone starting point so [`solve_ka`] converges strictly inside $k_a > 0$.
#[verified_engine::verified]
pub fn calibrate_ka_from_half_life(
    t_max_target: f64,
    half_life_h: f64,
    max_iter: usize,
    tolerance: f64,
) -> Result<(f64, f64), PharmacokineticsError> {
    if !t_max_target.is_finite()
        || t_max_target <= 0.0
        || !half_life_h.is_finite()
        || half_life_h <= 0.0
    {
        return Err(PharmacokineticsError::InvalidParameter(
            "t_max_target and half_life_h must be positive finite values".to_string(),
        ));
    }
    let ke = std::f64::consts::LN_2 / half_life_h;
    let inv_ke = 1.0 / ke;
    let initial_guess =
        if (t_max_target - inv_ke).abs() < math_commons::registry::TOLERANCE_STANDARD {
            return Ok((ke, ke));
        } else if t_max_target < inv_ke {
            ke
        } else {
            (ke * (-ke * t_max_target).exp()).max(1e-9)
        };
    let ka = solve_ka(t_max_target, ke, initial_guess, max_iter, tolerance)?;
    debug_assert!(ka > 0.0);
    debug_assert!(ke > 0.0);
    Ok((ka, ke))
}
