// [cite:engine_spectral]
//! Tapered spectral window functions (Rectangular, Hann, and Blackman) in symmetric and
//! DFT-even periodic conventions.

use crate::error::SpectralError;
use math_scalars::RealField;

/// Spectral apodization window family and endpoint convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WindowKind {
    /// Unit rectangular window $w_n = 1$.
    Rectangular,
    /// Symmetric Hann window $w_n = \frac{1}{2}\bigl(1 - \cos(\frac{2\pi n}{N - 1})\bigr)$.
    Hann,
    /// DFT-even periodic Hann window $w_n = \frac{1}{2}\bigl(1 - \cos(\frac{2\pi n}{N})\bigr)$ for STFT COLA.
    HannPeriodic,
    /// Symmetric three-term Blackman window $w_n = 0.42 - 0.5\cos(\frac{2\pi n}{N-1}) + 0.08\cos(\frac{4\pi n}{N-1})$.
    Blackman,
    /// DFT-even periodic three-term Blackman window with denominator $N$.
    BlackmanPeriodic,
}

/// Evaluates the symmetric Hann weight $w_{\text{idx}}$ of length `len`.
///
/// Returns `1` when `len == 1` and `idx == 0`, or `0` when `idx >= len`.
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn hann_weight<T: RealField>(idx: usize, len: usize) -> T {
    if idx >= len {
        return T::ZERO;
    }
    if len == 1 {
        return T::ONE;
    }
    let half = T::from_f64(0.5);
    let angle = T::TAU * T::from_usize(idx) / T::from_usize(len - 1);
    half * (T::ONE - angle.cos())
}

/// Evaluates the DFT-even periodic Hann weight $w_{\text{idx}} = \frac{1}{2}(1 - \cos(2\pi\,\text{idx}/N))$.
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn hann_periodic_weight<T: RealField>(idx: usize, len: usize) -> T {
    if idx >= len {
        return T::ZERO;
    }
    if len == 1 {
        return T::ONE;
    }
    let half = T::from_f64(0.5);
    let angle = T::TAU * T::from_usize(idx) / T::from_usize(len);
    half * (T::ONE - angle.cos())
}

/// Evaluates the symmetric three-term Blackman weight $w_{\text{idx}}$ of length `len`.
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn blackman_weight<T: RealField>(idx: usize, len: usize) -> T {
    if idx >= len {
        return T::ZERO;
    }
    if len == 1 {
        return T::ONE;
    }
    let a0 = T::from_f64(0.42);
    let a1 = T::from_f64(0.5);
    let a2 = T::from_f64(0.08);
    let phase = T::TAU * T::from_usize(idx) / T::from_usize(len - 1);
    (a0 - a1 * phase.cos() + a2 * (T::TWO * phase).cos()).max(T::ZERO)
}

/// Evaluates the DFT-even periodic three-term Blackman weight $w_{\text{idx}}$ of length `len`.
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn blackman_periodic_weight<T: RealField>(idx: usize, len: usize) -> T {
    if idx >= len {
        return T::ZERO;
    }
    if len == 1 {
        return T::ONE;
    }
    let a0 = T::from_f64(0.42);
    let a1 = T::from_f64(0.5);
    let a2 = T::from_f64(0.08);
    let phase = T::TAU * T::from_usize(idx) / T::from_usize(len);
    (a0 - a1 * phase.cos() + a2 * (T::TWO * phase).cos()).max(T::ZERO)
}

/// Evaluates the `idx`-th coefficient of `kind` over window length `len`.
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn window_weight<T: RealField>(kind: WindowKind, idx: usize, len: usize) -> T {
    if idx >= len {
        return T::ZERO;
    }
    match kind {
        WindowKind::Rectangular => T::ONE,
        WindowKind::Hann => hann_weight(idx, len),
        WindowKind::HannPeriodic => hann_periodic_weight(idx, len),
        WindowKind::Blackman => blackman_weight(idx, len),
        WindowKind::BlackmanPeriodic => blackman_periodic_weight(idx, len),
    }
}

/// Fills `weights` with `weights.len()` window coefficients of family `kind`.
#[verified_engine::verified]
pub fn try_fill_window<T: RealField>(
    kind: WindowKind,
    weights: &mut [T],
) -> Result<(), SpectralError> {
    let n = weights.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    for (idx, dst) in weights.iter_mut().enumerate() {
        *dst = window_weight(kind, idx, n);
    }
    debug_assert_eq!(weights.len(), n);
    Ok(())
}

/// Multiplies `samples` in-place by the tapered window `kind` of length `samples.len()`.
#[verified_engine::verified]
pub fn try_apply_window_inplace<T: RealField>(
    kind: WindowKind,
    samples: &mut [T],
) -> Result<(), SpectralError> {
    let n = samples.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if kind == WindowKind::Rectangular {
        return Ok(());
    }
    for (idx, s) in samples.iter_mut().enumerate() {
        *s *= window_weight(kind, idx, n);
    }
    debug_assert_eq!(samples.len(), n);
    Ok(())
}
