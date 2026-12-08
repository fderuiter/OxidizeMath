// [cite:engine_spectral]
//! Arbitrary-length 1D Discrete Fourier Transform via Rabiner, Schafer & Rader (1969) Bluestein
//! chirp convolution over a single radix-2 kernel and [`SolverWorkspace`] scratch buffers.

use crate::error::SpectralError;
use crate::radix2::{try_fft_radix2_interleaved_raw_inplace, try_fft_radix2_raw_inplace};
use math_memory::SolverWorkspace;
use math_scalars::{Complex, RealField};

#[inline]
pub(crate) fn bluestein_conv_len(n: usize) -> Result<usize, SpectralError> {
    if n <= 1 || n.is_power_of_two() {
        return Ok(0);
    }
    n.checked_mul(2)
        .and_then(|v| v.checked_sub(1))
        .and_then(usize::checked_next_power_of_two)
        .ok_or(SpectralError::ArithmeticOverflow)
}

/// Minimum byte capacity required in a [`SolverWorkspace`] for an arbitrary-length 1D FFT of size `n`.
///
/// Power-of-two lengths ($N = 2^p$) and $N \le 1$ require `0` bytes of workspace scratch.
#[must_use]
#[verified_engine::verified]
pub fn fft_1d_workspace_bytes<T: RealField>(n: usize) -> usize {
    let Ok(m) = bluestein_conv_len(n) else {
        return usize::MAX;
    };
    if m == 0 {
        return 0;
    }
    let align_pad = 3 * core::mem::align_of::<T>();
    m.saturating_mul(4)
        .saturating_mul(core::mem::size_of::<T>())
        .saturating_add(align_pad)
}

/// Worst-case byte capacity required in a [`SolverWorkspace`] for any 1D FFT of length up to `max_len`.
///
/// Unlike [`fft_1d_workspace_bytes`], which returns `0` for power-of-two lengths, this helper accounts
/// for non-power-of-two lengths strictly smaller than `max_len` (such as `max_len - 1` when `max_len`
/// is a power of two).
#[must_use]
#[verified_engine::verified]
pub fn fft_1d_max_workspace_bytes<T: RealField>(max_len: usize) -> usize {
    if max_len <= 2 {
        return 0;
    }
    if max_len.is_power_of_two() {
        fft_1d_workspace_bytes::<T>(max_len - 1)
    } else {
        fft_1d_workspace_bytes::<T>(max_len)
    }
}

#[inline]
#[verified_engine::verified]
fn chirp_unit_factor<T: RealField>(k: usize, n: usize, sign: T) -> (T, T) {
    debug_assert!(n > 0);
    let two_n = (n as u128) * 2;
    let rem = (((k as u128) * (k as u128)) % two_n) as usize;
    let angle = T::PI * T::from_usize(rem) / T::from_usize(n);
    let (s, c) = angle.sin_cos();
    (c, sign * s)
}

#[verified_engine::verified]
fn convolve_bluestein_buffers<T: RealField>(
    a: &mut [T],
    b: &mut [T],
    m: usize,
) -> Result<(), SpectralError> {
    debug_assert!(m.is_power_of_two() && a.len() >= 2 * m && b.len() >= 2 * m);
    try_fft_radix2_interleaved_raw_inplace(a, m, false, false)?;
    try_fft_radix2_interleaved_raw_inplace(b, m, false, false)?;
    for j in 0..m {
        let ar = a[2 * j];
        let ai = a[2 * j + 1];
        let br = b[2 * j];
        let bi = b[2 * j + 1];
        a[2 * j] = ar * br - ai * bi;
        a[2 * j + 1] = ar * bi + ai * br;
    }
    try_fft_radix2_interleaved_raw_inplace(a, m, true, true)
}

/// Arbitrary-length in-place 1D FFT/IFFT over `buf` using [`SolverWorkspace`] scratch.
///
/// ## Mathematical Formulation
/// Evaluates $X_k = \sum_{n=0}^{N-1} x_n \exp(\mp 2\pi i k n / N)$ for any $N \ge 1$.
/// When $N = 2^p$, dispatches directly to [`crate::try_fft_radix2_raw_inplace`] with zero scratch;
/// otherwise applies Bluestein's identity $2kn = k^2 + n^2 - (k - n)^2$ via radix-2 circular
/// convolution of length $M = \operatorname{next\_pow2}(2N - 1)$ (Rabiner, Schafer & Rader, 1969).
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(N \log N)$ arithmetic operations for every $N \ge 1$.
/// - **Space**: `0` bytes for $N = 2^p$, or $4 M \operatorname{sizeof}(T)$ bytes carved from `ws`.
///
/// ## Error Bounds & Conditioning
/// Modular chirp phase evaluation $((k^2) \bmod 2N)\pi / N$ prevents catastrophic argument-reduction
/// drift at large $k$, maintaining $\mathcal{O}(\varepsilon \log N)$ backward stability.
///
/// # Examples
/// ```rust
/// use engine_spectral::{fft_1d_workspace_bytes, try_fft_1d_inplace, try_ifft_1d_inplace};
/// use math_memory::ByteArena;
/// use math_scalars::{Complex, ComplexField};
///
/// let mut storage = [0u8; 4096];
/// let mut ws = ByteArena::new(&mut storage);
/// let mut data = [Complex::new(1.0_f64, 0.0); 7];
/// data[2] = Complex::new(-2.5, 0.75);
/// let orig = data;
/// try_fft_1d_inplace(&mut data, &mut ws).unwrap();
/// try_ifft_1d_inplace(&mut data, &mut ws).unwrap();
/// assert!((data[2] - orig[2]).modulus() < 1.0e-12);
/// ```
#[verified_engine::verified]
pub fn try_fft_1d_raw_inplace<T: RealField, W: SolverWorkspace + ?Sized>(
    buf: &mut [Complex<T>],
    inverse: bool,
    normalize: bool,
    ws: &mut W,
) -> Result<(), SpectralError> {
    let n = buf.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if n == 1 {
        return Ok(());
    }
    if n.is_power_of_two() {
        return try_fft_radix2_raw_inplace(buf, inverse, normalize);
    }

    let m = bluestein_conv_len(n)?;
    let mut cur = ws.cursor();
    let a = cur.alloc_slice::<T>(2 * m)?;
    let b = cur.alloc_slice::<T>(2 * m)?;
    let sign = if inverse { T::ONE } else { -T::ONE };

    b[0] = T::ONE;
    for k in 0..n {
        let (wr, wi) = chirp_unit_factor(k, n, sign);
        let x = buf[k];
        a[2 * k] = x.re * wr - x.im * wi;
        a[2 * k + 1] = x.re * wi + x.im * wr;
        if k > 0 {
            b[2 * k] = wr;
            b[2 * k + 1] = -wi;
            let wrap = 2 * (m - k);
            b[wrap] = wr;
            b[wrap + 1] = -wi;
        }
    }

    convolve_bluestein_buffers(a, b, m)?;
    let scale = if inverse && normalize {
        T::ONE / T::from_usize(n)
    } else {
        T::ONE
    };
    for (k, out) in buf.iter_mut().enumerate() {
        let (wr, wi) = chirp_unit_factor(k, n, sign);
        let cr = a[2 * k];
        let ci = a[2 * k + 1];
        out.re = (cr * wr - ci * wi) * scale;
        out.im = (cr * wi + ci * wr) * scale;
    }
    debug_assert!(m >= 2 * n - 1 && m.is_power_of_two());
    Ok(())
}

/// Forward arbitrary-length 1D FFT in-place over `buf` ($X_k = \sum_{n=0}^{N-1} x_n e^{-2\pi i k n / N}$).
#[inline]
#[verified_engine::verified]
pub fn try_fft_1d_inplace<T: RealField, W: SolverWorkspace + ?Sized>(
    buf: &mut [Complex<T>],
    ws: &mut W,
) -> Result<(), SpectralError> {
    try_fft_1d_raw_inplace(buf, false, false, ws)
}

/// Normalized inverse arbitrary-length 1D IFFT in-place over `buf` ($x_n = \frac{1}{N}\sum_{k=0}^{N-1} X_k e^{+2\pi i k n / N}$).
#[inline]
#[verified_engine::verified]
pub fn try_ifft_1d_inplace<T: RealField, W: SolverWorkspace + ?Sized>(
    buf: &mut [Complex<T>],
    ws: &mut W,
) -> Result<(), SpectralError> {
    try_fft_1d_raw_inplace(buf, true, true, ws)
}

/// Arbitrary-length in-place 1D FFT/IFFT over interleaved `[re_0, im_0, ..., re_{n-1}, im_{n-1}]`.
#[verified_engine::verified]
pub fn try_fft_1d_interleaved_raw_inplace<T: RealField, W: SolverWorkspace + ?Sized>(
    buf: &mut [T],
    n: usize,
    inverse: bool,
    normalize: bool,
    ws: &mut W,
) -> Result<(), SpectralError> {
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    let req = n.checked_mul(2).ok_or(SpectralError::ArithmeticOverflow)?;
    if buf.len() < req {
        return Err(SpectralError::BufferLengthMismatch {
            expected: req,
            actual: buf.len(),
        });
    }
    if n == 1 {
        return Ok(());
    }
    if n.is_power_of_two() {
        return try_fft_radix2_interleaved_raw_inplace(buf, n, inverse, normalize);
    }

    let m = bluestein_conv_len(n)?;
    let mut cur = ws.cursor();
    let a = cur.alloc_slice::<T>(2 * m)?;
    let b = cur.alloc_slice::<T>(2 * m)?;
    let sign = if inverse { T::ONE } else { -T::ONE };

    b[0] = T::ONE;
    for k in 0..n {
        let (wr, wi) = chirp_unit_factor(k, n, sign);
        let (xr, xi) = (buf[2 * k], buf[2 * k + 1]);
        a[2 * k] = xr * wr - xi * wi;
        a[2 * k + 1] = xr * wi + xi * wr;
        if k > 0 {
            b[2 * k] = wr;
            b[2 * k + 1] = -wi;
            let wrap = 2 * (m - k);
            b[wrap] = wr;
            b[wrap + 1] = -wi;
        }
    }

    convolve_bluestein_buffers(a, b, m)?;
    let scale = if inverse && normalize {
        T::ONE / T::from_usize(n)
    } else {
        T::ONE
    };
    for k in 0..n {
        let (wr, wi) = chirp_unit_factor(k, n, sign);
        let (cr, ci) = (a[2 * k], a[2 * k + 1]);
        buf[2 * k] = (cr * wr - ci * wi) * scale;
        buf[2 * k + 1] = (cr * wi + ci * wr) * scale;
    }
    debug_assert!(m >= 2 * n - 1 && m.is_power_of_two());
    Ok(())
}
