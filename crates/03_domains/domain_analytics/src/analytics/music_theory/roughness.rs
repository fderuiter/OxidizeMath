//! Plomp-Levelt / Sethares sensory roughness model for sinusoidal partials.

use crate::error::MusicTheoryError;
use verified_engine::verified;

const B1: f64 = 3.5;
const B2: f64 = 5.75;
const D_STAR: f64 = 0.24;
const S1: f64 = 0.0207;
const S2: f64 = 18.96;

/// A sinusoidal partial with frequency in Hz and non-negative amplitude.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Partial {
    /// Frequency in Hertz (must be finite and $> 0$).
    pub frequency_hz: f64,
    /// Linear amplitude (must be finite and $\ge 0$).
    pub amplitude: f64,
}

impl Partial {
    /// Constructs a validated sinusoidal partial.
    ///
    /// # Errors
    ///
    /// Returns [`MusicTheoryError::InvalidParameter`] when `frequency_hz` is not
    /// finite and strictly positive, or `amplitude` is not finite and
    /// non-negative.
    #[verified]
    pub fn new(frequency_hz: f64, amplitude: f64) -> Result<Self, MusicTheoryError> {
        if !frequency_hz.is_finite() || frequency_hz <= 0.0 {
            return Err(MusicTheoryError::InvalidParameter {
                name: "frequency_hz",
                value: frequency_hz,
            });
        }
        if !amplitude.is_finite() || amplitude < 0.0 {
            return Err(MusicTheoryError::InvalidParameter {
                name: "amplitude",
                value: amplitude,
            });
        }
        assert!(frequency_hz > 0.0 && amplitude >= 0.0);
        Ok(Self {
            frequency_hz,
            amplitude,
        })
    }
}

/// Evaluates the Plomp-Levelt / Sethares sensory roughness between two
/// sinusoidal partials.
///
/// # Mathematical Formulation
///
/// Let $f_{\min} = \min(f_1, f_2)$, $\Delta f = |f_2 - f_1|$, and
/// $s = \frac{d^*}{s_1 f_{\min} + s_2}$ with Sethares constants
/// $b_1 = 3.5$, $b_2 = 5.75$, $d^* = 0.24$, $s_1 = 0.0207$, $s_2 = 18.96$.
/// The pairwise roughness is
/// $$R(p_1, p_2) = \min(a_1, a_2)\,\bigl(e^{-b_1 s \Delta f} - e^{-b_2 s \Delta f}\bigr).$$
///
/// # Complexity & Allocation
///
/// $O(1)$ time, zero heap allocations.
///
/// # Errors
///
/// Returns [`MusicTheoryError::InvalidParameter`] if either partial has invalid
/// frequency or amplitude.
///
/// # Examples
///
/// ```
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::music_theory::{
///     plomp_levelt_pair_roughness, Partial,
/// };
///
/// let a4 = Partial::new(440.0, 1.0).unwrap();
/// let unison = plomp_levelt_pair_roughness(a4, a4).unwrap();
/// assert!(unison.abs() < 1e-12);
/// ```
#[verified]
pub fn plomp_levelt_pair_roughness(p1: Partial, p2: Partial) -> Result<f64, MusicTheoryError> {
    let _ = Partial::new(p1.frequency_hz, p1.amplitude)?;
    let _ = Partial::new(p2.frequency_hz, p2.amplitude)?;
    let f_min = p1.frequency_hz.min(p2.frequency_hz);
    let df = (p1.frequency_hz - p2.frequency_hz).abs();
    let s = D_STAR / (S1 * f_min + S2);
    let weight = p1.amplitude.min(p2.amplitude);
    let raw = (-B1 * s * df).exp() - (-B2 * s * df).exp();
    let val = (weight * raw).max(0.0);
    assert!(val.is_finite() && val >= 0.0);
    Ok(val)
}

/// Evaluates total Plomp-Levelt sensory roughness over all unordered pairs of
/// partials in a spectrum.
///
/// # Mathematical Formulation
///
/// $$R(\mathcal{P}) = \sum_{1 \le i < j \le m} R(p_i, p_j).$$
///
/// # Complexity & Allocation
///
/// $O(m^2)$ time, zero heap allocations.
///
/// # Errors
///
/// Returns [`MusicTheoryError::InvalidParameter`] if any partial is invalid.
///
/// # Examples
///
/// ```
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::music_theory::{
///     plomp_levelt_spectrum_roughness, Partial,
/// };
///
/// let octave = [Partial::new(440.0, 1.0).unwrap(), Partial::new(880.0, 1.0).unwrap()];
/// let minor_second = [Partial::new(440.0, 1.0).unwrap(), Partial::new(466.16, 1.0).unwrap()];
/// assert!(
///     plomp_levelt_spectrum_roughness(&minor_second).unwrap()
///         > plomp_levelt_spectrum_roughness(&octave).unwrap()
/// );
/// ```
#[verified]
pub fn plomp_levelt_spectrum_roughness(partials: &[Partial]) -> Result<f64, MusicTheoryError> {
    for &p in partials {
        let _ = Partial::new(p.frequency_hz, p.amplitude)?;
    }
    let mut total = 0.0;
    for i in 0..partials.len() {
        for j in (i + 1)..partials.len() {
            total += plomp_levelt_pair_roughness(partials[i], partials[j])?;
        }
    }
    assert!(total.is_finite() && total >= 0.0);
    Ok(total)
}
