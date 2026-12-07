// [cite:engine_spectral]
//! Exact even- and odd-grid zero-frequency centering (`fftshift` / `ifftshift`) and signed
//! Fourier mode index mappings.

use crate::error::SpectralError;
use math_commons::math_kernel::types::flatten_2d_index;

/// Maps a raw unshifted DFT bin `raw_idx` ($0 \le k < N$) to its centered display index (`fftshift`),
/// placing the zero-frequency DC bin (`raw_idx == 0`) at `len / 2`.
///
/// ## Mathematical Formulation
/// $$\operatorname{fftshift\_index}(k, N) = \bigl((k \bmod N) + \lfloor N / 2 \rfloor\bigr) \bmod N, \quad N \ge 1.$$
/// Returns `0` when `len == 0`.
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(1)$.
/// - **Space**: $\mathcal{O}(1)$ stack.
///
/// ## Error Bounds & Conditioning
/// Exact integer bijection on $\{0, \dots, N - 1\}$ with inverse [`ifftshift_index`] for both
/// even and odd grid sizes $N$.
///
/// # Examples
/// ```rust
/// use engine_spectral::{fftshift_index, ifftshift_index};
///
/// assert_eq!(fftshift_index(0, 33), 16);
/// assert_eq!(ifftshift_index(16, 33), 0);
/// ```
#[inline]
#[must_use]
#[verified_engine::verified]
pub const fn fftshift_index(raw_idx: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let half = len / 2;
    let wrapped = raw_idx % len;
    (wrapped + half) % len
}

/// Maps a centered display bin `disp_idx` ($0 \le d < N$, DC at `len / 2`) back to its raw unshifted
/// DFT bin (`ifftshift`).
///
/// ## Mathematical Formulation
/// $$\operatorname{ifftshift\_index}(d, N) = \bigl((d \bmod N) + N - \lfloor N / 2 \rfloor\bigr) \bmod N, \quad N \ge 1.$$
/// On odd grids $N = 2m + 1$, $N - \lfloor N / 2 \rfloor = m + 1 \ne \lfloor N / 2 \rfloor$,
/// guaranteeing $\operatorname{ifftshift\_index}(m, 2m + 1) = 0$ (exact DC preservation).
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(1)$.
/// - **Space**: $\mathcal{O}(1)$ stack.
///
/// ## Error Bounds & Conditioning
/// Exact inverse of [`fftshift_index`] on $\{0, \dots, N - 1\}$ for every $N \ge 1$.
///
/// # Examples
/// ```rust
/// use engine_spectral::{fftshift_index, ifftshift_index};
///
/// for n in [4_usize, 5, 32, 33] {
///     for i in 0..n {
///         assert_eq!(ifftshift_index(fftshift_index(i, n), n), i);
///         assert_eq!(fftshift_index(ifftshift_index(i, n), n), i);
///     }
/// }
/// ```
#[inline]
#[must_use]
#[verified_engine::verified]
pub const fn ifftshift_index(disp_idx: usize, len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let shift = len - (len / 2);
    let wrapped = disp_idx % len;
    (wrapped + shift) % len
}

/// Returns the signed integer Fourier mode $\tilde{k} \in [-\lfloor (N - 1)/2 \rfloor, \lfloor N / 2 \rfloor]$
/// associated with raw DFT bin `raw_idx` of length `len`.
#[inline]
#[must_use]
#[verified_engine::verified]
pub const fn signed_mode_index(raw_idx: usize, len: usize) -> isize {
    if len == 0 {
        return 0;
    }
    let k = raw_idx % len;
    if k <= len / 2 {
        k as isize
    } else {
        (k as isize) - (len as isize)
    }
}

/// Copies an unshifted 1D DFT spectrum `raw` into zero-centered order in `shifted_out`.
#[verified_engine::verified]
pub fn try_fftshift_1d<T: Copy>(raw: &[T], shifted_out: &mut [T]) -> Result<(), SpectralError> {
    let n = raw.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if shifted_out.len() != n {
        return Err(SpectralError::BufferLengthMismatch {
            expected: n,
            actual: shifted_out.len(),
        });
    }
    for (disp, dst) in shifted_out.iter_mut().enumerate() {
        *dst = raw[ifftshift_index(disp, n)];
    }
    debug_assert_eq!(shifted_out.len(), n);
    Ok(())
}

/// Copies a zero-centered 1D spectrum `shifted` back into raw DFT order in `raw_out`.
#[verified_engine::verified]
pub fn try_ifftshift_1d<T: Copy>(shifted: &[T], raw_out: &mut [T]) -> Result<(), SpectralError> {
    let n = shifted.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if raw_out.len() != n {
        return Err(SpectralError::BufferLengthMismatch {
            expected: n,
            actual: raw_out.len(),
        });
    }
    for (raw, dst) in raw_out.iter_mut().enumerate() {
        *dst = shifted[fftshift_index(raw, n)];
    }
    debug_assert_eq!(raw_out.len(), n);
    Ok(())
}

/// Copies an unshifted row-major 2D DFT spectrum (`width x height`) into zero-centered order.
#[verified_engine::verified]
pub fn try_fftshift_2d<T: Copy>(
    raw: &[T],
    shifted_out: &mut [T],
    width: usize,
    height: usize,
) -> Result<(), SpectralError> {
    if width == 0 || height == 0 {
        return Err(SpectralError::InvalidDimension { width, height });
    }
    let total = width
        .checked_mul(height)
        .ok_or(SpectralError::ArithmeticOverflow)?;
    if raw.len() != total {
        return Err(SpectralError::BufferLengthMismatch {
            expected: total,
            actual: raw.len(),
        });
    }
    if shifted_out.len() != total {
        return Err(SpectralError::BufferLengthMismatch {
            expected: total,
            actual: shifted_out.len(),
        });
    }
    for dy in 0..height {
        let ry = ifftshift_index(dy, height);
        for dx in 0..width {
            let rx = ifftshift_index(dx, width);
            shifted_out[flatten_2d_index(dx, dy, width)] = raw[flatten_2d_index(rx, ry, width)];
        }
    }
    debug_assert_eq!(shifted_out.len(), total);
    Ok(())
}

/// Copies a zero-centered row-major 2D spectrum (`width x height`) back into raw DFT order.
#[verified_engine::verified]
pub fn try_ifftshift_2d<T: Copy>(
    shifted: &[T],
    raw_out: &mut [T],
    width: usize,
    height: usize,
) -> Result<(), SpectralError> {
    if width == 0 || height == 0 {
        return Err(SpectralError::InvalidDimension { width, height });
    }
    let total = width
        .checked_mul(height)
        .ok_or(SpectralError::ArithmeticOverflow)?;
    if shifted.len() != total {
        return Err(SpectralError::BufferLengthMismatch {
            expected: total,
            actual: shifted.len(),
        });
    }
    if raw_out.len() != total {
        return Err(SpectralError::BufferLengthMismatch {
            expected: total,
            actual: raw_out.len(),
        });
    }
    for ry in 0..height {
        let dy = fftshift_index(ry, height);
        for rx in 0..width {
            let dx = fftshift_index(rx, width);
            raw_out[flatten_2d_index(rx, ry, width)] = shifted[flatten_2d_index(dx, dy, width)];
        }
    }
    debug_assert_eq!(raw_out.len(), total);
    Ok(())
}
