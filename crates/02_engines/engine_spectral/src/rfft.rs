// [cite:engine_spectral]
//! Packed Hermitian 1D and 2D Real-to-Complex (`RFFT`) and Complex-to-Real (`IRFFT`) transforms
//! over [`SolverWorkspace`] scratch storage.

use crate::bluestein::{fft_1d_workspace_bytes, try_fft_1d_interleaved_raw_inplace};
use crate::error::SpectralError;
use math_commons::math_kernel::types::flatten_2d_index;
use math_memory::SolverWorkspace;
use math_scalars::{Complex, RealField};

/// Minimum byte capacity required in [`SolverWorkspace`] for [`try_rfft_1d`] of length `n`.
#[must_use]
#[verified_engine::verified]
pub fn rfft_1d_workspace_bytes<T: RealField>(n: usize) -> usize {
    let buf_bytes = n
        .saturating_mul(2)
        .saturating_mul(core::mem::size_of::<T>())
        .saturating_add(2 * core::mem::align_of::<T>());
    buf_bytes.saturating_add(fft_1d_workspace_bytes::<T>(n))
}

/// Minimum byte capacity required in [`SolverWorkspace`] for [`try_irfft_1d`] reconstructing length `n`.
#[inline]
#[must_use]
#[verified_engine::verified]
pub fn irfft_1d_workspace_bytes<T: RealField>(n: usize) -> usize {
    rfft_1d_workspace_bytes::<T>(n)
}

/// Computes the packed Hermitian 1D forward RFFT of `input` (`len == N`) into `output` (`len == N/2 + 1`).
///
/// ## Mathematical Formulation
/// For $x \in \mathbb{R}^N$, conjugate symmetry $X_{N - k} = \overline{X_k}$ permits storing only the
/// non-redundant half-spectrum:
/// $$X_k = \sum_{n=0}^{N-1} x_n e^{-2\pi i k n / N}, \quad k = 0, \dots, \lfloor N/2 \rfloor.$$
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(N \log N)$ for arbitrary $N \ge 1$.
/// - **Space**: $2N \operatorname{sizeof}(T)$ plus 1D Bluestein scratch in `ws`.
///
/// ## Error Bounds & Conditioning
/// Enforces exact real DC ($\Im X_0 = 0$) and Nyquist ($\Im X_{N/2} = 0$ for even $N$) bins;
/// round-trip error with [`try_irfft_1d`] is $\mathcal{O}(\varepsilon \log N)$.
///
/// # Examples
/// ```rust
/// use engine_spectral::{rfft_1d_workspace_bytes, try_irfft_1d, try_rfft_1d};
/// use math_memory::ByteArena;
/// use math_scalars::Complex;
///
/// let signal = [1.0_f64, -0.5, 2.25, 0.75, -1.5, 0.25, 1.1];
/// let mut spec = [Complex::new(0.0, 0.0); 4];
/// let mut recon = [0.0_f64; 7];
/// let mut buf = [0u8; 4096];
/// let mut ws = ByteArena::new(&mut buf);
/// try_rfft_1d(&signal, &mut spec, &mut ws).unwrap();
/// try_irfft_1d(&spec, &mut recon, &mut ws).unwrap();
/// assert!((recon[2] - signal[2]).abs() < 1.0e-12);
/// ```
#[verified_engine::verified]
pub fn try_rfft_1d<T: RealField, W: SolverWorkspace + ?Sized>(
    input: &[T],
    output: &mut [Complex<T>],
    ws: &mut W,
) -> Result<(), SpectralError> {
    let n = input.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    let bins = n / 2 + 1;
    if output.len() != bins {
        return Err(SpectralError::BufferLengthMismatch {
            expected: bins,
            actual: output.len(),
        });
    }
    let mut cur = ws.cursor();
    let work = cur.alloc_slice::<T>(2 * n)?;
    let mut sub_ws = cur.into_arena();
    for (i, &val) in input.iter().enumerate() {
        work[2 * i] = val;
        work[2 * i + 1] = T::ZERO;
    }
    try_fft_1d_interleaved_raw_inplace(work, n, false, false, &mut sub_ws)?;
    for k in 0..bins {
        let im = if k == 0 || (n.is_multiple_of(2) && k == n / 2) {
            T::ZERO
        } else {
            work[2 * k + 1]
        };
        output[k] = Complex::new(work[2 * k], im);
    }
    debug_assert_eq!(output.len(), bins);
    Ok(())
}

/// Reconstructs a real length-`N` signal in `output` from its packed Hermitian half-spectrum
/// `spectrum` (`len == N/2 + 1`).
#[verified_engine::verified]
pub fn try_irfft_1d<T: RealField, W: SolverWorkspace + ?Sized>(
    spectrum: &[Complex<T>],
    output: &mut [T],
    ws: &mut W,
) -> Result<(), SpectralError> {
    let n = output.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    let bins = n / 2 + 1;
    if spectrum.len() != bins {
        return Err(SpectralError::BufferLengthMismatch {
            expected: bins,
            actual: spectrum.len(),
        });
    }
    let mut cur = ws.cursor();
    let work = cur.alloc_slice::<T>(2 * n)?;
    let mut sub_ws = cur.into_arena();
    work[0] = spectrum[0].re;
    work[1] = T::ZERO;
    for k in 1..bins {
        let z = spectrum[k];
        if n.is_multiple_of(2) && k == n / 2 {
            work[2 * k] = z.re;
            work[2 * k + 1] = T::ZERO;
        } else {
            work[2 * k] = z.re;
            work[2 * k + 1] = z.im;
            let mirror = n - k;
            work[2 * mirror] = z.re;
            work[2 * mirror + 1] = -z.im;
        }
    }
    try_fft_1d_interleaved_raw_inplace(work, n, true, true, &mut sub_ws)?;
    for (i, dst) in output.iter_mut().enumerate() {
        *dst = work[2 * i];
    }
    debug_assert_eq!(spectrum.len(), bins);
    Ok(())
}

/// Minimum byte capacity required in [`SolverWorkspace`] for [`try_rfft_2d`] on a `width x height` real grid.
#[must_use]
#[verified_engine::verified]
pub fn rfft_2d_workspace_bytes<T: RealField>(width: usize, height: usize) -> usize {
    let row_bytes = rfft_1d_workspace_bytes::<T>(width);
    let col_bytes = height
        .saturating_mul(2)
        .saturating_mul(core::mem::size_of::<T>())
        .saturating_add(2 * core::mem::align_of::<T>())
        .saturating_add(fft_1d_workspace_bytes::<T>(height));
    row_bytes.max(col_bytes)
}

/// Minimum byte capacity required in [`SolverWorkspace`] for [`try_irfft_2d`] on a `width x height` real grid.
#[must_use]
#[verified_engine::verified]
pub fn irfft_2d_workspace_bytes<T: RealField>(width: usize, height: usize) -> usize {
    let half_w = width / 2 + 1;
    let spec_bytes = height
        .saturating_mul(half_w)
        .saturating_mul(2)
        .saturating_mul(core::mem::size_of::<T>())
        .saturating_add(2 * core::mem::align_of::<T>());
    let col_bytes = height
        .saturating_mul(2)
        .saturating_mul(core::mem::size_of::<T>())
        .saturating_add(2 * core::mem::align_of::<T>())
        .saturating_add(fft_1d_workspace_bytes::<T>(height));
    let row_bytes = width
        .saturating_mul(2)
        .saturating_mul(core::mem::size_of::<T>())
        .saturating_add(2 * core::mem::align_of::<T>())
        .saturating_add(fft_1d_workspace_bytes::<T>(width));
    spec_bytes.saturating_add(col_bytes.max(row_bytes))
}

/// Computes the packed Hermitian 2D forward RFFT of row-major `input` (`width x height`)
/// into `output` (`height x (width / 2 + 1)`).
#[verified_engine::verified]
pub fn try_rfft_2d<T: RealField, W: SolverWorkspace + ?Sized>(
    input: &[T],
    output: &mut [Complex<T>],
    width: usize,
    height: usize,
    ws: &mut W,
) -> Result<(), SpectralError> {
    if width == 0 || height == 0 {
        return Err(SpectralError::InvalidDimension { width, height });
    }
    let total_in = width
        .checked_mul(height)
        .ok_or(SpectralError::ArithmeticOverflow)?;
    if input.len() != total_in {
        return Err(SpectralError::BufferLengthMismatch {
            expected: total_in,
            actual: input.len(),
        });
    }
    let half_w = width / 2 + 1;
    let total_out = height
        .checked_mul(half_w)
        .ok_or(SpectralError::ArithmeticOverflow)?;
    if output.len() != total_out {
        return Err(SpectralError::BufferLengthMismatch {
            expected: total_out,
            actual: output.len(),
        });
    }
    for y in 0..height {
        try_rfft_1d(
            &input[y * width..(y + 1) * width],
            &mut output[y * half_w..(y + 1) * half_w],
            ws,
        )?;
    }
    if height > 1 {
        let mut cur = ws.cursor();
        let col = cur.alloc_slice::<T>(2 * height)?;
        let mut sub_ws = cur.into_arena();
        for kx in 0..half_w {
            for y in 0..height {
                let z = output[flatten_2d_index(kx, y, half_w)];
                col[2 * y] = z.re;
                col[2 * y + 1] = z.im;
            }
            try_fft_1d_interleaved_raw_inplace(col, height, false, false, &mut sub_ws)?;
            for y in 0..height {
                output[flatten_2d_index(kx, y, half_w)] = Complex::new(col[2 * y], col[2 * y + 1]);
            }
        }
    }
    debug_assert_eq!(output.len(), total_out);
    Ok(())
}

#[verified_engine::verified]
fn irfft_2d_rows_from_interleaved<T: RealField, W: SolverWorkspace + ?Sized>(
    spec_work: &[T],
    output: &mut [T],
    width: usize,
    height: usize,
    ws: &mut W,
) -> Result<(), SpectralError> {
    let half_w = width / 2 + 1;
    let mut cur = ws.cursor();
    let row_work = cur.alloc_slice::<T>(2 * width)?;
    let mut sub_ws = cur.into_arena();
    for y in 0..height {
        let row_base = 2 * y * half_w;
        row_work[0] = spec_work[row_base];
        row_work[1] = T::ZERO;
        for kx in 1..half_w {
            let re = spec_work[row_base + 2 * kx];
            let im = spec_work[row_base + 2 * kx + 1];
            if width.is_multiple_of(2) && kx == width / 2 {
                row_work[2 * kx] = re;
                row_work[2 * kx + 1] = T::ZERO;
            } else {
                row_work[2 * kx] = re;
                row_work[2 * kx + 1] = im;
                let mirror = width - kx;
                row_work[2 * mirror] = re;
                row_work[2 * mirror + 1] = -im;
            }
        }
        try_fft_1d_interleaved_raw_inplace(row_work, width, true, true, &mut sub_ws)?;
        let out_row = &mut output[y * width..(y + 1) * width];
        for (x, dst) in out_row.iter_mut().enumerate() {
            *dst = row_work[2 * x];
        }
    }
    debug_assert!(width >= 1 && height >= 1);
    Ok(())
}

/// Reconstructs a row-major real 2D field `output` (`width x height`) from its packed Hermitian
/// spectrum `spectrum` (`height x (width / 2 + 1)`).
#[verified_engine::verified]
pub fn try_irfft_2d<T: RealField, W: SolverWorkspace + ?Sized>(
    spectrum: &[Complex<T>],
    output: &mut [T],
    width: usize,
    height: usize,
    ws: &mut W,
) -> Result<(), SpectralError> {
    if width == 0 || height == 0 {
        return Err(SpectralError::InvalidDimension { width, height });
    }
    let total_out = width
        .checked_mul(height)
        .ok_or(SpectralError::ArithmeticOverflow)?;
    if output.len() != total_out {
        return Err(SpectralError::BufferLengthMismatch {
            expected: total_out,
            actual: output.len(),
        });
    }
    let half_w = width / 2 + 1;
    let total_in = height
        .checked_mul(half_w)
        .ok_or(SpectralError::ArithmeticOverflow)?;
    if spectrum.len() != total_in {
        return Err(SpectralError::BufferLengthMismatch {
            expected: total_in,
            actual: spectrum.len(),
        });
    }

    let mut cur = ws.cursor();
    let spec_work = cur.alloc_slice::<T>(2 * total_in)?;
    let mut sub_ws = cur.into_arena();
    for (idx, z) in spectrum.iter().enumerate() {
        spec_work[2 * idx] = z.re;
        spec_work[2 * idx + 1] = z.im;
    }
    if height > 1 {
        let mut col_cur = sub_ws.cursor();
        let col = col_cur.alloc_slice::<T>(2 * height)?;
        let mut col_ws = col_cur.into_arena();
        for kx in 0..half_w {
            for y in 0..height {
                let idx = 2 * (y * half_w + kx);
                col[2 * y] = spec_work[idx];
                col[2 * y + 1] = spec_work[idx + 1];
            }
            try_fft_1d_interleaved_raw_inplace(col, height, true, true, &mut col_ws)?;
            for y in 0..height {
                let idx = 2 * (y * half_w + kx);
                spec_work[idx] = col[2 * y];
                spec_work[idx + 1] = col[2 * y + 1];
            }
        }
    }
    irfft_2d_rows_from_interleaved(spec_work, output, width, height, &mut sub_ws)
}
