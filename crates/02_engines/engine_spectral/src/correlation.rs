// [cite:engine_spectral]
//! Zero-padded linear cross-correlation $\operatorname{IFFT}(\overline{S_1} \cdot S_2)$ and
//! signed time-delay estimation over [`SolverWorkspace`] scratch storage.

use crate::error::SpectralError;
use crate::radix2::try_fft_radix2_interleaved_raw_inplace;
use math_memory::SolverWorkspace;
use math_scalars::RealField;

/// Padded radix-2 FFT length $M = \operatorname{next\_pow2}(2N - 1)$ required to eliminate
/// circular wrap-around aliasing in linear cross-correlation of length-`n` signals.
#[inline]
pub fn cross_correlate_padded_len(n: usize) -> Result<usize, SpectralError> {
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    n.checked_mul(2)
        .and_then(|v| v.checked_sub(1))
        .and_then(usize::checked_next_power_of_two)
        .ok_or(SpectralError::ArithmeticOverflow)
}

/// Minimum byte capacity required in [`SolverWorkspace`] for [`try_cross_correlate_real`] and
/// [`try_estimate_time_delay`] on length-`n` signals.
#[must_use]
#[verified_engine::verified]
pub fn cross_correlate_workspace_bytes<T: RealField>(n: usize) -> usize {
    let Ok(m) = cross_correlate_padded_len(n) else {
        return usize::MAX;
    };
    m.saturating_mul(4)
        .saturating_mul(core::mem::size_of::<T>())
        .saturating_add(3 * core::mem::align_of::<T>())
}

#[verified_engine::verified]
fn validate_finite_pair_and_means<T: RealField>(
    signal_1: &[T],
    signal_2: &[T],
    remove_mean: bool,
) -> Result<(T, T), SpectralError> {
    let n = signal_1.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if signal_2.len() != n {
        return Err(SpectralError::BufferLengthMismatch {
            expected: n,
            actual: signal_2.len(),
        });
    }
    let mut sum_1 = T::ZERO;
    let mut sum_2 = T::ZERO;
    for (&x, &y) in signal_1.iter().zip(signal_2.iter()) {
        if !x.is_finite() || !y.is_finite() {
            return Err(SpectralError::NonFiniteInput);
        }
        sum_1 += x;
        sum_2 += y;
    }
    if remove_mean {
        let inv_n = T::ONE / T::from_usize(n);
        debug_assert!(n >= 1);
        Ok((sum_1 * inv_n, sum_2 * inv_n))
    } else {
        Ok((T::ZERO, T::ZERO))
    }
}

#[verified_engine::verified]
fn compute_padded_xcorr_in_buffers<T: RealField>(
    signal_1: &[T],
    signal_2: &[T],
    mean_1: T,
    mean_2: T,
    s1_buf: &mut [T],
    s2_buf: &mut [T],
    m: usize,
) -> Result<(), SpectralError> {
    debug_assert!(m.is_power_of_two() && s1_buf.len() >= 2 * m && s2_buf.len() >= 2 * m);
    for (i, (&x, &y)) in signal_1.iter().zip(signal_2.iter()).enumerate() {
        s1_buf[2 * i] = x - mean_1;
        s2_buf[2 * i] = y - mean_2;
    }
    try_fft_radix2_interleaved_raw_inplace(s1_buf, m, false, false)?;
    try_fft_radix2_interleaved_raw_inplace(s2_buf, m, false, false)?;
    for k in 0..m {
        let (a_re, a_im) = (s1_buf[2 * k], s1_buf[2 * k + 1]);
        let (b_re, b_im) = (s2_buf[2 * k], s2_buf[2 * k + 1]);
        // conj(S1[k]) * S2[k] = (a_re - i a_im)(b_re + i b_im)
        s1_buf[2 * k] = a_re * b_re + a_im * b_im;
        s1_buf[2 * k + 1] = a_re * b_im - a_im * b_re;
    }
    try_fft_radix2_interleaved_raw_inplace(s1_buf, m, true, true)
}

/// Computes the zero-padded linear cross-correlation $R_{12}(\ell) = \sum_{n} s_{1, n}\, s_{2, n + \ell}$
/// via $\operatorname{IFFT}(\overline{S_1} \cdot S_2)$ into `corr_out` (`len == next_pow2(2N - 1)`).
///
/// Non-negative lags $\ell \in \{0, \dots, N - 1\}$ occupy `corr_out[0..N]`; negative lags
/// $\ell = -k$ ($k \in \{1, \dots, N - 1\}$) occupy `corr_out[M - k]`.
#[verified_engine::verified]
pub fn try_cross_correlate_real<T: RealField, W: SolverWorkspace + ?Sized>(
    signal_1: &[T],
    signal_2: &[T],
    corr_out: &mut [T],
    ws: &mut W,
) -> Result<(), SpectralError> {
    let (mean_1, mean_2) = validate_finite_pair_and_means(signal_1, signal_2, false)?;
    let m = cross_correlate_padded_len(signal_1.len())?;
    if corr_out.len() != m {
        return Err(SpectralError::BufferLengthMismatch {
            expected: m,
            actual: corr_out.len(),
        });
    }
    let mut cur = ws.cursor();
    let s1_buf = cur.alloc_slice::<T>(2 * m)?;
    let s2_buf = cur.alloc_slice::<T>(2 * m)?;
    compute_padded_xcorr_in_buffers(signal_1, signal_2, mean_1, mean_2, s1_buf, s2_buf, m)?;
    for (k, dst) in corr_out.iter_mut().enumerate() {
        *dst = s1_buf[2 * k];
    }
    debug_assert_eq!(corr_out.len(), m);
    Ok(())
}

/// Estimates the signed propagation delay $\Delta t = \ell^\star / f_s$ by which `signal_2` lags
/// behind `signal_1` ($s_2(t) \approx s_1(t - \Delta t) \implies \Delta t > 0$) via zero-padded
/// $\operatorname{IFFT}(\overline{S_1} \cdot S_2)$.
///
/// ## Mathematical Formulation
/// Zero-pads mean-centered (when `remove_mean == true`) length-$N$ signals to
/// $M = \operatorname{next\_pow2}(2N - 1)$, evaluates
/// $R_{12}(\ell) = \mathcal{F}^{-1}\{\overline{\mathcal{F}(s_1)} \cdot \mathcal{F}(s_2)\}_{\ell \bmod M}$,
/// and selects $\ell^\star = \arg\max_{\ell \in \{-(N-1),\dots, N-1\}} R_{12}(\ell)$, returning $\ell^\star / f_s$.
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(N \log N)$.
/// - **Space**: $4 M \operatorname{sizeof}(T)$ scratch bytes carved from `ws`.
///
/// ## Error Bounds & Conditioning
/// Zero-padding to $M \ge 2N - 1$ eliminates circular wrap-around aliasing across the entire
/// linear lag support $\{-(N-1), \dots, N-1\}$; rejects non-positive/non-finite `sample_rate`, empty or
/// mismatched slices, and `NaN`/`Inf` samples.
///
/// # Examples
/// ```rust
/// use engine_spectral::{cross_correlate_workspace_bytes, try_estimate_time_delay};
/// use math_memory::ByteArena;
///
/// let mut s1 = [0.0_f64; 100];
/// let mut s2 = [0.0_f64; 100];
/// s1[20] = 1.0;
/// s2[32] = 1.0; // s2 lags s1 by +12 samples (+0.12 s at 100 Hz)
/// let mut buf = [0u8; 16384];
/// let mut ws = ByteArena::new(&mut buf);
/// let dt = try_estimate_time_delay(&s1, &s2, 100.0, true, &mut ws).unwrap();
/// assert!((dt - 0.12).abs() < 1.0e-12);
/// ```
#[verified_engine::verified]
pub fn try_estimate_time_delay<T: RealField, W: SolverWorkspace + ?Sized>(
    signal_1: &[T],
    signal_2: &[T],
    sample_rate: T,
    remove_mean: bool,
    ws: &mut W,
) -> Result<T, SpectralError> {
    if !sample_rate.is_finite() {
        return Err(SpectralError::NonFiniteInput);
    }
    if sample_rate <= T::ZERO {
        return Err(SpectralError::InvalidParameter);
    }
    let (mean_1, mean_2) = validate_finite_pair_and_means(signal_1, signal_2, remove_mean)?;
    let n = signal_1.len();
    if n == 1 {
        return Ok(T::ZERO);
    }
    let m = cross_correlate_padded_len(n)?;
    let mut cur = ws.cursor();
    let s1_buf = cur.alloc_slice::<T>(2 * m)?;
    let s2_buf = cur.alloc_slice::<T>(2 * m)?;
    compute_padded_xcorr_in_buffers(signal_1, signal_2, mean_1, mean_2, s1_buf, s2_buf, m)?;

    let mut best_val = s1_buf[0];
    let mut best_lag: isize = 0;
    for lag in 1..n {
        let pos_val = s1_buf[2 * lag];
        if pos_val > best_val {
            best_val = pos_val;
            best_lag = lag as isize;
        }
        let neg_val = s1_buf[2 * (m - lag)];
        let tie_margin = if best_lag == lag as isize {
            T::from_f64(64.0) * T::EPSILON * best_val.abs().max(T::ONE)
        } else {
            T::ZERO
        };
        if neg_val > best_val + tie_margin {
            best_val = neg_val;
            best_lag = -(lag as isize);
        }
    }
    if best_val <= T::ZERO {
        return Ok(T::ZERO);
    }
    let lag_scalar = if best_lag >= 0 {
        T::from_usize(best_lag as usize)
    } else {
        -T::from_usize((-best_lag) as usize)
    };
    debug_assert!(best_lag.unsigned_abs() < n);
    Ok(lag_scalar / sample_rate)
}
