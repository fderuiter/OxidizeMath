// [cite:engine_spectral]
//! Short-Time Fourier Transform (STFT) complex frames and power spectrograms over
//! [`SolverWorkspace`] scratch buffers.

use crate::error::SpectralError;
use crate::rfft::{rfft_1d_workspace_bytes, try_rfft_1d};
use crate::windows::{WindowKind, window_weight};
use math_memory::SolverWorkspace;
use math_scalars::{Complex, RealField};

/// Computes the number of complete STFT frames of `window_len` separated by `hop_size`
/// inside a real signal of length `signal_len`.
///
/// ## Mathematical Formulation
/// $$M = 1 + \left\lfloor \frac{L - W}{H} \right\rfloor, \quad L \ge W \ge 1,\; H \ge 1.$$
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(1)$.
/// - **Space**: $\mathcal{O}(1)$ stack.
///
/// ## Error Bounds & Conditioning
/// Rejects `window_len == 0` or `hop_size == 0` with [`SpectralError::InvalidWindowConfig`],
/// empty signals with [`SpectralError::EmptyInput`], and `signal_len < window_len` with
/// [`SpectralError::BufferLengthMismatch`].
///
/// # Examples
/// ```rust
/// use engine_spectral::stft_num_frames;
///
/// assert_eq!(stft_num_frames(1024, 256, 128).unwrap(), 7);
/// ```
#[verified_engine::verified]
pub fn stft_num_frames(
    signal_len: usize,
    window_len: usize,
    hop_size: usize,
) -> Result<usize, SpectralError> {
    if window_len == 0 || hop_size == 0 {
        return Err(SpectralError::InvalidWindowConfig {
            window_len,
            hop_size,
        });
    }
    if signal_len == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if signal_len < window_len {
        return Err(SpectralError::BufferLengthMismatch {
            expected: window_len,
            actual: signal_len,
        });
    }
    let frames = 1 + (signal_len - window_len) / hop_size;
    debug_assert!(frames >= 1);
    Ok(frames)
}

/// Minimum byte capacity required in [`SolverWorkspace`] for [`try_stft`] and [`try_stft_power`].
#[must_use]
#[verified_engine::verified]
pub fn stft_workspace_bytes<T: RealField>(window_len: usize) -> usize {
    let frame_and_weights = window_len
        .saturating_mul(4)
        .saturating_mul(core::mem::size_of::<T>())
        .saturating_add(4 * core::mem::align_of::<T>());
    frame_and_weights.saturating_add(rfft_1d_workspace_bytes::<T>(window_len))
}

/// Evaluates the packed Hermitian Short-Time Fourier Transform of `signal` into row-major
/// `frames_out` (`num_frames * (window_len / 2 + 1)`), returning `num_frames`.
///
/// ## Mathematical Formulation
/// $$S_{m, k} = \sum_{n=0}^{W-1} x_{m H + n}\, w_n\, e^{-2\pi i k n / W}, \quad
/// m \in \{0, \dots, M - 1\},\; k \in \{0, \dots, \lfloor W/2 \rfloor\}.$$
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(M W \log W)$.
/// - **Space**: Pre-tabulated window weights + 1D RFFT scratch carved once from `ws`.
///
/// ## Error Bounds & Conditioning
/// Pre-computes $w_n$ once per call and delegates each frame to [`try_rfft_1d`] with zero heap allocation.
///
/// # Examples
/// ```rust
/// use engine_spectral::{stft_num_frames, stft_workspace_bytes, try_stft, WindowKind};
/// use math_memory::ByteArena;
/// use math_scalars::Complex;
///
/// let signal = [1.0_f64; 64];
/// let frames = stft_num_frames(64, 16, 8).unwrap();
/// let mut out = [Complex::new(0.0, 0.0); 7 * 9];
/// let mut buf = [0u8; 4096];
/// let mut ws = ByteArena::new(&mut buf);
/// assert_eq!(try_stft(&signal, 16, 8, WindowKind::HannPeriodic, &mut out, &mut ws).unwrap(), frames);
/// ```
#[verified_engine::verified]
pub fn try_stft<T: RealField, W: SolverWorkspace + ?Sized>(
    signal: &[T],
    window_len: usize,
    hop_size: usize,
    window: WindowKind,
    frames_out: &mut [Complex<T>],
    ws: &mut W,
) -> Result<usize, SpectralError> {
    let num_frames = stft_num_frames(signal.len(), window_len, hop_size)?;
    let bins = window_len / 2 + 1;
    let expected = num_frames
        .checked_mul(bins)
        .ok_or(SpectralError::ArithmeticOverflow)?;
    if frames_out.len() != expected {
        return Err(SpectralError::BufferLengthMismatch {
            expected,
            actual: frames_out.len(),
        });
    }
    let mut cur = ws.cursor();
    let weights = cur.alloc_slice::<T>(window_len)?;
    let frame_buf = cur.alloc_slice::<T>(window_len)?;
    let mut sub_ws = cur.into_arena();
    for (i, w) in weights.iter_mut().enumerate() {
        *w = window_weight(window, i, window_len);
    }
    for m in 0..num_frames {
        let base = m * hop_size;
        for i in 0..window_len {
            frame_buf[i] = signal[base + i] * weights[i];
        }
        let out_slice = &mut frames_out[m * bins..(m + 1) * bins];
        try_rfft_1d(frame_buf, out_slice, &mut sub_ws)?;
    }
    debug_assert_eq!(frames_out.len(), expected);
    Ok(num_frames)
}

/// Evaluates the real power spectrogram $|S_{m, k}|^2$ of `signal` into row-major `power_out`
/// (`num_frames * (window_len / 2 + 1)`), returning `num_frames`.
#[verified_engine::verified]
pub fn try_stft_power<T: RealField, W: SolverWorkspace + ?Sized>(
    signal: &[T],
    window_len: usize,
    hop_size: usize,
    window: WindowKind,
    power_out: &mut [T],
    ws: &mut W,
) -> Result<usize, SpectralError> {
    let num_frames = stft_num_frames(signal.len(), window_len, hop_size)?;
    let bins = window_len / 2 + 1;
    let expected = num_frames
        .checked_mul(bins)
        .ok_or(SpectralError::ArithmeticOverflow)?;
    if power_out.len() != expected {
        return Err(SpectralError::BufferLengthMismatch {
            expected,
            actual: power_out.len(),
        });
    }
    let mut cur = ws.cursor();
    let weights = cur.alloc_slice::<T>(window_len)?;
    let work = cur.alloc_slice::<T>(2 * window_len)?;
    let mut sub_ws = cur.into_arena();
    for (i, w) in weights.iter_mut().enumerate() {
        *w = window_weight(window, i, window_len);
    }
    for m in 0..num_frames {
        let base = m * hop_size;
        for i in 0..window_len {
            work[2 * i] = signal[base + i] * weights[i];
            work[2 * i + 1] = T::ZERO;
        }
        crate::bluestein::try_fft_1d_interleaved_raw_inplace(
            work,
            window_len,
            false,
            false,
            &mut sub_ws,
        )?;
        let row = &mut power_out[m * bins..(m + 1) * bins];
        for (k, dst) in row.iter_mut().enumerate() {
            let re = work[2 * k];
            let im = if k == 0 || (window_len.is_multiple_of(2) && k == window_len / 2) {
                T::ZERO
            } else {
                work[2 * k + 1]
            };
            *dst = re * re + im * im;
        }
    }
    debug_assert_eq!(power_out.len(), expected);
    Ok(num_frames)
}
