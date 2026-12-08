// [cite:actuarial_mathematics]
//! Pollaczek-Khinchine compound geometric solvers for light- and heavy-tailed ultimate ruin.

use crate::actuarial::risk::panjer::{FrequencyLaw, panjer_recursion_into};
use crate::error::ActuarialError;
#[cfg(feature = "alloc")]
use alloc::vec;
use libm::{exp, pow};

/// Heavy-tailed Pareto Type II (Lomax) claim severity distribution:
/// $\bar{F}(x) = (1 + x / \beta)^{-\alpha}$ for $x \ge 0$.
///
/// Mean claim size is $\mu = \beta / (\alpha - 1)$ and equilibrium tail is
/// $\bar{F}_e(x) = (1 + x / \beta)^{-(\alpha - 1)}$.
///
/// Reference: Embrechts, Klüppelberg & Mikosch (1997), DOI: `10.1007/978-3-642-33483-2`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Analytical equilibrium tail avoids numerical quadrature error for heavy-tailed severities
/// whose moment generating function does not exist.
///
/// # Domain of Validity
/// Requires finite $\alpha > 1$ (finite mean) and $\beta > 0$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ParetoSeverity {
    /// Tail shape index $\alpha > 1$.
    pub alpha: f64,
    /// Scale parameter $\beta > 0$.
    pub scale: f64,
}

impl ParetoSeverity {
    /// Constructs a validated Pareto Type II (Lomax) claim severity.
    #[verified_engine::verified]
    pub fn new(alpha: f64, scale: f64) -> Result<Self, ActuarialError> {
        if !alpha.is_finite() || alpha <= 1.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "alpha",
                value: alpha,
            });
        }
        if !scale.is_finite() || scale <= 0.0 {
            return Err(ActuarialError::InvalidParameter {
                name: "scale",
                value: scale,
            });
        }
        Ok(Self { alpha, scale })
    }

    /// Returns the expected claim severity $\mu = \beta / (\alpha - 1)$.
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.scale / (self.alpha - 1.0)
    }

    /// Evaluates the equilibrium survival function $\bar{F}_e(x) = (1 + x / \beta)^{-(\alpha - 1)}$.
    #[verified_engine::verified]
    pub fn equilibrium_survival(&self, x: f64) -> f64 {
        if x <= 0.0 {
            return 1.0;
        }
        pow(1.0 + x / self.scale, -(self.alpha - 1.0)).clamp(0.0, 1.0)
    }
}

/// Ultimate ruin probability evaluation result from Pollaczek-Khinchine recursion.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RuinResult {
    /// Initial surplus $u \ge 0$.
    pub initial_surplus: f64,
    /// Relative security loading $\theta > 0$.
    pub security_loading: f64,
    /// Ultimate ruin probability $\psi(u) \in [0, 1]$.
    pub ruin_probability: f64,
    /// Ultimate survival probability $\phi(u) = 1 - \psi(u)$.
    pub survival_probability: f64,
}

/// Evaluates exact Cramér-Lundberg ultimate ruin probability for exponential claim severity
/// with mean $\mu$:
/// $$\psi(u) = \frac{1}{1 + \theta} \exp\!\left(-\frac{\theta u}{(1 + \theta)\mu}\right)$$
///
/// Reference: Embrechts, Klüppelberg & Mikosch (1997), DOI: `10.1007/978-3-642-33483-2`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Closed-form exponential formula with non-negative surplus and loading checks.
///
/// # Domain of Validity
/// Requires finite $u \ge 0$, $\theta > 0$, and $\mu > 0$.
#[verified_engine::verified]
pub fn exponential_ruin_exact(
    initial_surplus: f64,
    security_loading: f64,
    mean_claim: f64,
) -> Result<RuinResult, ActuarialError> {
    if !initial_surplus.is_finite() || initial_surplus < 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "initial_surplus",
            value: initial_surplus,
        });
    }
    if !security_loading.is_finite() || security_loading <= 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "security_loading",
            value: security_loading,
        });
    }
    if !mean_claim.is_finite() || mean_claim <= 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "mean_claim",
            value: mean_claim,
        });
    }
    let q = 1.0 / (1.0 + security_loading);
    let psi =
        (q * exp(-(security_loading * initial_surplus) / ((1.0 + security_loading) * mean_claim)))
            .clamp(0.0, 1.0);
    Ok(RuinResult {
        initial_surplus,
        security_loading,
        ruin_probability: psi,
        survival_probability: (1.0 - psi).clamp(0.0, 1.0),
    })
}

/// Evaluates Pollaczek-Khinchine ultimate ruin probability $\psi(u)$ for any equilibrium survival
/// function $\bar{F}_e(x)$ using caller-supplied scratch slices with zero heap allocations.
///
/// $$\psi(u) = 1 - (1 - q) \sum_{n=0}^{\infty} q^n F_e^{*n}(u), \qquad q = \frac{1}{1 + \theta}$$
///
/// Reference: Embrechts, Klüppelberg & Mikosch (1997), DOI: `10.1007/978-3-642-33483-2`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Discretizes the equilibrium distribution $F_e$ onto a uniform lattice of `steps` cells using
/// midpoint rounding and solves the exact compound-geometric Panjer recursion in-place.
///
/// # Domain of Validity
/// Requires finite $u \ge 0$, $\theta > 0$, `steps >= 1`, and `fe_scratch.len() >= steps + 1` and
/// `pmf_scratch.len() >= steps + 1`.
#[verified_engine::verified]
pub fn pollaczek_khinchine_ruin_into<F>(
    initial_surplus: f64,
    security_loading: f64,
    steps: usize,
    equilibrium_survival: F,
    fe_scratch: &mut [f64],
    pmf_scratch: &mut [f64],
) -> Result<RuinResult, ActuarialError>
where
    F: Fn(f64) -> f64,
{
    if !initial_surplus.is_finite() || initial_surplus < 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "initial_surplus",
            value: initial_surplus,
        });
    }
    if !security_loading.is_finite() || security_loading <= 0.0 {
        return Err(ActuarialError::InvalidParameter {
            name: "security_loading",
            value: security_loading,
        });
    }
    if steps == 0 {
        return Err(ActuarialError::DimensionMismatch {
            expected: 1,
            actual: 0,
        });
    }
    let n = steps + 1;
    if fe_scratch.len() < n || pmf_scratch.len() < n {
        return Err(ActuarialError::InsufficientScratch {
            required: n,
            actual: fe_scratch.len().min(pmf_scratch.len()),
        });
    }
    let q = 1.0 / (1.0 + security_loading);
    if initial_surplus == 0.0 {
        return Ok(RuinResult {
            initial_surplus: 0.0,
            security_loading,
            ruin_probability: q,
            survival_probability: 1.0 - q,
        });
    }
    let h = initial_surplus / (steps as f64);
    discretize_equilibrium_midpoint(h, steps, equilibrium_survival, &mut fe_scratch[..n]);
    panjer_recursion_into(
        FrequencyLaw::Geometric { q },
        &fe_scratch[..n],
        &mut pmf_scratch[..n],
    )?;
    let phi: f64 = pmf_scratch[..n].iter().sum::<f64>().clamp(0.0, 1.0);
    Ok(RuinResult {
        initial_surplus,
        security_loading,
        ruin_probability: (1.0 - phi).clamp(0.0, 1.0),
        survival_probability: phi,
    })
}

#[verified_engine::verified]
fn discretize_equilibrium_midpoint<F>(h: f64, steps: usize, surv: F, fe_pmf: &mut [f64])
where
    F: Fn(f64) -> f64,
{
    let mut prev_cdf = 0.0;
    for (j, slot) in fe_pmf.iter_mut().enumerate().take(steps + 1) {
        let upper = if j == steps {
            (steps as f64) * h
        } else {
            ((j as f64) + 0.5) * h
        };
        let cdf = (1.0 - surv(upper)).clamp(prev_cdf, 1.0);
        *slot = (cdf - prev_cdf).max(0.0);
        prev_cdf = cdf;
    }
}

/// Allocates and evaluates Pollaczek-Khinchine ultimate ruin probability for Pareto Type II claims.
///
/// $$\psi(u) = 1 - \phi(u), \qquad \bar{F}_e(x) = \left(1 + \frac{x}{\beta}\right)^{-(\alpha - 1)}$$
///
/// Reference: Embrechts, Klüppelberg & Mikosch (1997), DOI: `10.1007/978-3-642-33483-2`;
/// [`docs/math_specs/domain_actuarial.md`](../../../../../../docs/math_specs/domain_actuarial.md).
///
/// # Stability
/// Delegates to [`pollaczek_khinchine_ruin_into`].
///
/// # Domain of Validity
/// Requires finite $u \ge 0$, $\theta > 0$, and `steps >= 1`.
#[cfg(feature = "alloc")]
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn pollaczek_khinchine_pareto_ruin(
    severity: ParetoSeverity,
    initial_surplus: f64,
    security_loading: f64,
    steps: usize,
) -> Result<RuinResult, ActuarialError> {
    let n = steps.saturating_add(1);
    let mut fe = vec![0.0; n];
    let mut pmf = vec![0.0; n];
    pollaczek_khinchine_ruin_into(
        initial_surplus,
        security_loading,
        steps,
        |x| severity.equilibrium_survival(x),
        &mut fe,
        &mut pmf,
    )
}
