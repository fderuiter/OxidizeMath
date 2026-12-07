// [cite:engine_spectral]
//! Arbitrary-length 2D Discrete Fourier Transform (`width x height`) over row-major buffers
//! and [`SolverWorkspace`] scratch storage.

use crate::bluestein::{
    fft_1d_workspace_bytes, try_fft_1d_interleaved_raw_inplace, try_fft_1d_raw_inplace,
};
use crate::error::SpectralError;
use math_commons::math_kernel::types::flatten_2d_index;
use math_memory::SolverWorkspace;
use math_scalars::{Complex, RealField};

/// Minimum byte capacity required in a [`SolverWorkspace`] for an arbitrary-length 2D FFT
/// over a `width x height` complex grid.
#[must_use]
#[verified_engine::verified]
pub fn fft_2d_workspace_bytes<T: RealField>(width: usize, height: usize) -> usize {
    let col_bytes = height
        .saturating_mul(2)
        .saturating_mul(core::mem::size_of::<T>())
        .saturating_add(2 * core::mem::align_of::<T>());
    let row_fft = fft_1d_workspace_bytes::<T>(width);
    let col_fft = fft_1d_workspace_bytes::<T>(height);
    col_bytes.saturating_add(row_fft.max(col_fft))
}

/// Arbitrary-length in-place row-major 2D FFT/IFFT over `buf` (`len == width * height`).
///
/// ## Mathematical Formulation
/// Separable 2D discrete Fourier transform over $(x, y) \in \{0,\dots,W-1\}\times\{0,\dots,H-1\}$:
/// $$X[k_y, k_x] = \sum_{y=0}^{H-1} \left(\sum_{x=0}^{W-1} x[y, x] e^{\mp 2\pi i k_x x / W}\right) e^{\mp 2\pi i k_y y / H},$$
/// scaled by $\frac{1}{W H}$ when `inverse && normalize`.
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(W H (\log W + \log H))$ via 1D row and column radix-2 / Bluestein transforms.
/// - **Space**: Column gather buffer of $2 H \operatorname{sizeof}(T)$ bytes plus 1D Bluestein scratch in `ws`.
///
/// ## Error Bounds & Conditioning
/// Inherits $\mathcal{O}(\varepsilon (\log W + \log H))$ backward error from 1D radix-2 and Bluestein stages.
///
/// # Examples
/// ```rust
/// use engine_spectral::{try_fft_2d_inplace, try_ifft_2d_inplace};
/// use math_memory::ByteArena;
/// use math_scalars::{Complex, ComplexField};
///
/// let mut arena = [0u8; 8192];
/// let mut ws = ByteArena::new(&mut arena);
/// let mut grid = [Complex::new(0.0_f64, 0.0); 35]; // 7 x 5 odd-prime grid
/// grid[11] = Complex::new(3.0, -1.25);
/// let orig = grid;
/// try_fft_2d_inplace(&mut grid, 7, 5, &mut ws).unwrap();
/// try_ifft_2d_inplace(&mut grid, 7, 5, &mut ws).unwrap();
/// assert!((grid[11] - orig[11]).modulus() < 1.0e-12);
/// ```
#[verified_engine::verified]
pub fn try_fft_2d_raw_inplace<T: RealField, W: SolverWorkspace + ?Sized>(
    buf: &mut [Complex<T>],
    width: usize,
    height: usize,
    inverse: bool,
    normalize: bool,
    ws: &mut W,
) -> Result<(), SpectralError> {
    if width == 0 || height == 0 {
        return Err(SpectralError::InvalidDimension { width, height });
    }
    let total = width
        .checked_mul(height)
        .ok_or(SpectralError::ArithmeticOverflow)?;
    if buf.len() != total {
        return Err(SpectralError::BufferLengthMismatch {
            expected: total,
            actual: buf.len(),
        });
    }

    for y in 0..height {
        let start = flatten_2d_index(0, y, width);
        try_fft_1d_raw_inplace(&mut buf[start..start + width], inverse, normalize, ws)?;
    }

    if height > 1 {
        let mut cur = ws.cursor();
        let col_interleaved = cur.alloc_slice::<T>(2 * height)?;
        let mut sub_ws = cur.into_arena();
        for x in 0..width {
            for y in 0..height {
                let z = buf[flatten_2d_index(x, y, width)];
                col_interleaved[2 * y] = z.re;
                col_interleaved[2 * y + 1] = z.im;
            }
            try_fft_1d_interleaved_raw_inplace(
                col_interleaved,
                height,
                inverse,
                normalize,
                &mut sub_ws,
            )?;
            for y in 0..height {
                buf[flatten_2d_index(x, y, width)] =
                    Complex::new(col_interleaved[2 * y], col_interleaved[2 * y + 1]);
            }
        }
    }
    debug_assert_eq!(buf.len(), total);
    Ok(())
}

/// Forward arbitrary-length 2D FFT in-place over row-major `buf` (`width x height`).
#[inline]
#[verified_engine::verified]
pub fn try_fft_2d_inplace<T: RealField, W: SolverWorkspace + ?Sized>(
    buf: &mut [Complex<T>],
    width: usize,
    height: usize,
    ws: &mut W,
) -> Result<(), SpectralError> {
    try_fft_2d_raw_inplace(buf, width, height, false, false, ws)
}

/// Normalized inverse arbitrary-length 2D IFFT in-place over row-major `buf` (`width x height`).
#[inline]
#[verified_engine::verified]
pub fn try_ifft_2d_inplace<T: RealField, W: SolverWorkspace + ?Sized>(
    buf: &mut [Complex<T>],
    width: usize,
    height: usize,
    ws: &mut W,
) -> Result<(), SpectralError> {
    try_fft_2d_raw_inplace(buf, width, height, true, true, ws)
}

/// Arbitrary-length in-place 2D FFT/IFFT over interleaved `[re, im]` row-major `buf` (`len >= 2 * width * height`).
#[verified_engine::verified]
pub fn try_fft_2d_interleaved_raw_inplace<T: RealField, W: SolverWorkspace + ?Sized>(
    buf: &mut [T],
    width: usize,
    height: usize,
    inverse: bool,
    normalize: bool,
    ws: &mut W,
) -> Result<(), SpectralError> {
    if width == 0 || height == 0 {
        return Err(SpectralError::InvalidDimension { width, height });
    }
    let req = width
        .checked_mul(height)
        .and_then(|c| c.checked_mul(2))
        .ok_or(SpectralError::ArithmeticOverflow)?;
    if buf.len() < req {
        return Err(SpectralError::BufferLengthMismatch {
            expected: req,
            actual: buf.len(),
        });
    }
    let row_stride = 2 * width;
    for y in 0..height {
        let start = y * row_stride;
        try_fft_1d_interleaved_raw_inplace(
            &mut buf[start..start + row_stride],
            width,
            inverse,
            normalize,
            ws,
        )?;
    }
    if height > 1 {
        let mut cur = ws.cursor();
        let col_buf = cur.alloc_slice::<T>(2 * height)?;
        let mut sub_ws = cur.into_arena();
        for x in 0..width {
            for y in 0..height {
                let idx = 2 * flatten_2d_index(x, y, width);
                col_buf[2 * y] = buf[idx];
                col_buf[2 * y + 1] = buf[idx + 1];
            }
            try_fft_1d_interleaved_raw_inplace(col_buf, height, inverse, normalize, &mut sub_ws)?;
            for y in 0..height {
                let idx = 2 * flatten_2d_index(x, y, width);
                buf[idx] = col_buf[2 * y];
                buf[idx + 1] = col_buf[2 * y + 1];
            }
        }
    }
    debug_assert!(buf.len() >= req);
    Ok(())
}
