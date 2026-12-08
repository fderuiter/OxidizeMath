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
    /// Symmetric Hamming window $w_n = 0.54 - 0.46\cos(\frac{2\pi n}{N - 1})$.
    Hamming,
    /// DFT-even periodic Hamming window $w_n = 0.54 - 0.46\cos(\frac{2\pi n}{N})$.
    HammingPeriodic,
    /// Symmetric four-term minimum Blackman-Harris window ($-92\text{ dB}$ sidelobes).
    BlackmanHarris,
    /// DFT-even periodic four-term minimum Blackman-Harris window.
    BlackmanHarrisPeriodic,
    /// Kaiser-Bessel window parameterized by $\beta = \text{beta\_milli} / 1000$.
    KaiserBetaMilli(u32),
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

/// Evaluates the symmetric Hamming weight $w_{\text{idx}} = 0.54 - 0.46\cos(2\pi\,\text{idx}/(N - 1))$.
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn hamming_weight<T: RealField>(idx: usize, len: usize) -> T {
    if idx >= len {
        return T::ZERO;
    }
    if len == 1 {
        return T::ONE;
    }
    let phase = T::TAU * T::from_usize(idx) / T::from_usize(len - 1);
    T::from_f64(0.54) - T::from_f64(0.46) * phase.cos()
}

/// Evaluates the DFT-even periodic Hamming weight $w_{\text{idx}} = 0.54 - 0.46\cos(2\pi\,\text{idx}/N)$.
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn hamming_periodic_weight<T: RealField>(idx: usize, len: usize) -> T {
    if idx >= len {
        return T::ZERO;
    }
    if len == 1 {
        return T::ONE;
    }
    let phase = T::TAU * T::from_usize(idx) / T::from_usize(len);
    T::from_f64(0.54) - T::from_f64(0.46) * phase.cos()
}

/// Evaluates the symmetric four-term minimum Blackman-Harris weight ($-92\text{ dB}$ sidelobes).
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn blackman_harris_weight<T: RealField>(idx: usize, len: usize) -> T {
    if idx >= len {
        return T::ZERO;
    }
    if len == 1 {
        return T::ONE;
    }
    let phase = T::TAU * T::from_usize(idx) / T::from_usize(len - 1);
    (T::from_f64(0.35875) - T::from_f64(0.48829) * phase.cos()
        + T::from_f64(0.14128) * (T::TWO * phase).cos()
        - T::from_f64(0.01168) * (T::from_f64(3.0) * phase).cos())
    .max(T::ZERO)
}

/// Evaluates the DFT-even periodic four-term minimum Blackman-Harris weight.
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn blackman_harris_periodic_weight<T: RealField>(idx: usize, len: usize) -> T {
    if idx >= len {
        return T::ZERO;
    }
    if len == 1 {
        return T::ONE;
    }
    let phase = T::TAU * T::from_usize(idx) / T::from_usize(len);
    (T::from_f64(0.35875) - T::from_f64(0.48829) * phase.cos()
        + T::from_f64(0.14128) * (T::TWO * phase).cos()
        - T::from_f64(0.01168) * (T::from_f64(3.0) * phase).cos())
    .max(T::ZERO)
}

/// Evaluates the exponentially scaled modified Bessel function $e^{-|x|} I_0(x)$ using `RealField`
/// operations only, switching from the power series ($|x| \le 15$) to the Hankel asymptotic
/// expansion ($|x| > 15$) to prevent overflow at large arguments.
#[inline]
#[verified_engine::verified]
fn bessel_i0e<T: RealField>(x: T) -> T {
    if !x.is_finite() {
        return T::ZERO;
    }
    let ax = x.abs();
    let tol = T::EPSILON * T::from_f64(0.25);
    if ax <= T::from_f64(15.0) {
        let half_x = ax * T::HALF;
        let sq = half_x * half_x;
        let mut term = T::ONE;
        let mut sum = T::ONE;
        for k in 1..=64 {
            let kf = T::from_usize(k);
            term = term * sq / (kf * kf);
            sum += term;
            if term <= sum * tol {
                break;
            }
        }
        return sum * (-ax).exp();
    }
    let inv_eight_ax = (T::ONE / ax) * T::from_f64(0.125);
    let mut term = T::ONE;
    let mut sum = T::ONE;
    for k in 1..=32 {
        let odd = T::from_usize(2 * k - 1);
        let next_term = term * (odd * odd) * inv_eight_ax / T::from_usize(k);
        if next_term > term {
            break;
        }
        term = next_term;
        sum += term;
        if term <= sum * tol {
            break;
        }
    }
    sum / (T::TAU.sqrt() * ax.sqrt())
}

/// Evaluates the symmetric Kaiser-Bessel weight $w_{\text{idx}} = I_0(\beta\sqrt{1 - u^2}) / I_0(\beta)$
/// where $u = \frac{2\,\text{idx}}{N - 1} - 1$.
///
/// Uses exponentially scaled Bessel evaluation $e^{\beta(\sqrt{1-u^2}-1)} I_{0e}(\beta\sqrt{1-u^2}) / I_{0e}(\beta)$
/// so large $\beta$ never overflows, and returns `0` for non-finite `beta` or out-of-bounds `idx`.
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn kaiser_weight<T: RealField>(idx: usize, len: usize, beta: T) -> T {
    if idx >= len || !beta.is_finite() {
        return T::ZERO;
    }
    let beta_abs = beta.abs();
    if len == 1 || beta_abs == T::ZERO {
        return T::ONE;
    }
    let u = T::TWO * T::from_usize(idx) / T::from_usize(len - 1) - T::ONE;
    let rad = (T::ONE - u * u).max(T::ZERO).sqrt();
    let denom = bessel_i0e(beta_abs);
    if denom == T::ZERO || !denom.is_finite() {
        return T::ZERO;
    }
    let arg = beta_abs * rad;
    (arg - beta_abs).exp() * (bessel_i0e(arg) / denom)
}

/// Fills `weights` with a symmetric Kaiser-Bessel window of parameter `beta`.
#[verified_engine::verified]
pub fn try_fill_kaiser_window<T: RealField>(
    beta: T,
    weights: &mut [T],
) -> Result<(), SpectralError> {
    let n = weights.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if !beta.is_finite() {
        return Err(SpectralError::NonFiniteInput);
    }
    for (idx, dst) in weights.iter_mut().enumerate() {
        *dst = kaiser_weight(idx, n, beta);
    }
    Ok(())
}

/// Multiplies `samples` in-place by a symmetric Kaiser-Bessel window of parameter `beta`.
#[verified_engine::verified]
pub fn try_apply_kaiser_window_inplace<T: RealField>(
    beta: T,
    samples: &mut [T],
) -> Result<(), SpectralError> {
    let n = samples.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if !beta.is_finite() {
        return Err(SpectralError::NonFiniteInput);
    }
    for (idx, s) in samples.iter_mut().enumerate() {
        *s *= kaiser_weight(idx, n, beta);
    }
    Ok(())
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
        WindowKind::Hamming => hamming_weight(idx, len),
        WindowKind::HammingPeriodic => hamming_periodic_weight(idx, len),
        WindowKind::BlackmanHarris => blackman_harris_weight(idx, len),
        WindowKind::BlackmanHarrisPeriodic => blackman_harris_periodic_weight(idx, len),
        WindowKind::KaiserBetaMilli(milli) => {
            kaiser_weight(idx, len, T::from_f64(milli as f64 * 1e-3))
        }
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
