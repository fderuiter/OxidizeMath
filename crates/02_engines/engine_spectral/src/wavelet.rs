// [cite:engine_spectral]
//! Orthogonal periodic 1D Discrete Wavelet Transforms (Haar and Daubechies-4 `db4`) over
//! [`SolverWorkspace`] scratch buffers.

use crate::error::SpectralError;
use math_memory::SolverWorkspace;
use math_scalars::RealField;

/// Orthogonal discrete wavelet filter family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WaveletKind {
    /// Two-tap orthogonal Haar wavelet ($L = 2$, 1 vanishing moment).
    Haar,
    /// Four-tap orthogonal Daubechies-4 (`db4`, $D_4$, $L = 4$, 2 vanishing moments).
    Db4,
}

#[inline]
#[verified_engine::verified]
fn qmf_filters<T: RealField>(kind: WaveletKind) -> ([T; 4], [T; 4], usize) {
    match kind {
        WaveletKind::Haar => {
            let s = T::HALF.sqrt();
            ([s, s, T::ZERO, T::ZERO], [s, -s, T::ZERO, T::ZERO], 2)
        }
        WaveletKind::Db4 => {
            let sqrt3 = T::from_f64(3.0).sqrt();
            let denom = T::from_f64(4.0) * T::TWO.sqrt();
            let h0 = (T::ONE + sqrt3) / denom;
            let h1 = (T::from_f64(3.0) + sqrt3) / denom;
            let h2 = (T::from_f64(3.0) - sqrt3) / denom;
            let h3 = (T::ONE - sqrt3) / denom;
            ([h0, h1, h2, h3], [h3, -h2, h1, -h0], 4)
        }
    }
}

/// Minimum byte capacity required in [`SolverWorkspace`] for multi-level [`try_dwt_1d`] / [`try_idwt_1d`].
#[must_use]
#[verified_engine::verified]
pub fn dwt_1d_workspace_bytes<T: RealField>(n: usize) -> usize {
    n.saturating_mul(core::mem::size_of::<T>())
        .saturating_add(2 * core::mem::align_of::<T>())
}

/// Single-level periodic orthogonal 1D DWT splitting `input` (`len == 2M`) into
/// `[approx_0..M, detail_0..M]` in `output`.
#[verified_engine::verified]
pub fn try_dwt_1d_step<T: RealField>(
    input: &[T],
    output: &mut [T],
    kind: WaveletKind,
) -> Result<(), SpectralError> {
    let n = input.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if !n.is_multiple_of(2) {
        return Err(SpectralError::InvalidWaveletLevel {
            length: n,
            level: 1,
        });
    }
    if output.len() != n {
        return Err(SpectralError::BufferLengthMismatch {
            expected: n,
            actual: output.len(),
        });
    }
    let half = n / 2;
    let (h, g, taps) = qmf_filters::<T>(kind);
    for i in 0..half {
        let mut approx = T::ZERO;
        let mut detail = T::ZERO;
        for m in 0..taps {
            let sample = input[(2 * i + m) % n];
            approx += h[m] * sample;
            detail += g[m] * sample;
        }
        output[i] = approx;
        output[half + i] = detail;
    }
    debug_assert_eq!(2 * half, n);
    Ok(())
}

/// Single-level periodic orthogonal 1D inverse DWT reconstructing `output` (`len == 2M`)
/// from `[approx_0..M, detail_0..M]` in `coeffs`.
#[verified_engine::verified]
pub fn try_idwt_1d_step<T: RealField>(
    coeffs: &[T],
    output: &mut [T],
    kind: WaveletKind,
) -> Result<(), SpectralError> {
    let n = coeffs.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if !n.is_multiple_of(2) {
        return Err(SpectralError::InvalidWaveletLevel {
            length: n,
            level: 1,
        });
    }
    if output.len() != n {
        return Err(SpectralError::BufferLengthMismatch {
            expected: n,
            actual: output.len(),
        });
    }
    output.fill(T::ZERO);
    let half = n / 2;
    let (h, g, taps) = qmf_filters::<T>(kind);
    for i in 0..half {
        let ai = coeffs[i];
        let di = coeffs[half + i];
        for m in 0..taps {
            let idx = (2 * i + m) % n;
            output[idx] += h[m] * ai + g[m] * di;
        }
    }
    debug_assert_eq!(2 * half, n);
    Ok(())
}

/// Multi-level in-place orthogonal 1D DWT (Mallat pyramid cascade) over `signal` using `ws`.
///
/// ## Mathematical Formulation
/// Applies $J = \text{levels}$ orthogonal QMF stages (`Haar` or Daubechies-4 `Db4`) on nested
/// approximation subspaces $V_0 \supset V_1 \supset \dots \supset V_J$, packing
/// $[a_J, d_J, d_{J-1}, \dots, d_1]$ in-place with exact Parseval energy conservation $\|c\|_2 = \|x\|_2$.
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(L N)$ where $L \in \{2, 4\}$ is filter tap count.
/// - **Space**: $N \operatorname{sizeof}(T)$ scratch bytes carved from `ws`.
///
/// ## Error Bounds & Conditioning
/// Orthogonal QMF bank has condition number $\kappa_2(W) = 1$; round-trip error with [`try_idwt_1d`]
/// is bounded by $\mathcal{O}(J \varepsilon)$.
///
/// # Examples
/// ```rust
/// use engine_spectral::{try_dwt_1d, try_idwt_1d, WaveletKind};
/// use math_memory::ByteArena;
///
/// let mut x = [1.0_f64, 2.0, -1.5, 0.5, 3.0, -0.25, 0.75, 1.25];
/// let orig = x;
/// let mut buf = [0u8; 256];
/// let mut ws = ByteArena::new(&mut buf);
/// try_dwt_1d(&mut x, 3, WaveletKind::Db4, &mut ws).unwrap();
/// try_idwt_1d(&mut x, 3, WaveletKind::Db4, &mut ws).unwrap();
/// assert!((x[4] - orig[4]).abs() < 1.0e-13);
/// ```
#[verified_engine::verified]
pub fn try_dwt_1d<T: RealField, W: SolverWorkspace + ?Sized>(
    signal: &mut [T],
    levels: usize,
    kind: WaveletKind,
    ws: &mut W,
) -> Result<(), SpectralError> {
    let n = signal.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if levels == 0 || levels >= (usize::BITS as usize) {
        return Err(SpectralError::InvalidWaveletLevel {
            length: n,
            level: levels,
        });
    }
    let divisor = 1_usize << levels;
    if !n.is_multiple_of(divisor) {
        return Err(SpectralError::InvalidWaveletLevel {
            length: n,
            level: levels,
        });
    }
    let mut cur = ws.cursor();
    let scratch = cur.alloc_slice::<T>(n)?;
    let mut cur_len = n;
    for _ in 0..levels {
        try_dwt_1d_step(&signal[..cur_len], &mut scratch[..cur_len], kind)?;
        signal[..cur_len].copy_from_slice(&scratch[..cur_len]);
        cur_len /= 2;
    }
    debug_assert!(cur_len >= 1);
    Ok(())
}

/// Multi-level in-place orthogonal 1D inverse DWT reconstructing `coeffs` over `levels` stages.
#[verified_engine::verified]
pub fn try_idwt_1d<T: RealField, W: SolverWorkspace + ?Sized>(
    coeffs: &mut [T],
    levels: usize,
    kind: WaveletKind,
    ws: &mut W,
) -> Result<(), SpectralError> {
    let n = coeffs.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if levels == 0 || levels >= (usize::BITS as usize) {
        return Err(SpectralError::InvalidWaveletLevel {
            length: n,
            level: levels,
        });
    }
    let divisor = 1_usize << levels;
    if !n.is_multiple_of(divisor) {
        return Err(SpectralError::InvalidWaveletLevel {
            length: n,
            level: levels,
        });
    }
    let mut cur = ws.cursor();
    let scratch = cur.alloc_slice::<T>(n)?;
    let mut cur_len = n >> (levels - 1);
    for _ in 0..levels {
        try_idwt_1d_step(&coeffs[..cur_len], &mut scratch[..cur_len], kind)?;
        coeffs[..cur_len].copy_from_slice(&scratch[..cur_len]);
        cur_len *= 2;
    }
    debug_assert_eq!(cur_len, n * 2);
    Ok(())
}
