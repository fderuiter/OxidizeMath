// [cite:engine_spectral]
//! Zero-scratch iterative radix-2 Cooley-Tukey 1D FFT and IFFT over [`math_scalars::Complex`] and
//! interleaved `(re, im)` buffers.

use crate::error::SpectralError;
use math_scalars::{Complex, RealField};

#[verified_engine::verified]
fn bit_reverse_complex<T: RealField>(buf: &mut [Complex<T>]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
}

#[verified_engine::verified]
fn bit_reverse_interleaved<T: RealField>(buf: &mut [T], n: usize) {
    debug_assert!(n.is_power_of_two() && buf.len() >= 2 * n);
    let mut j = 0_usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(2 * i, 2 * j);
            buf.swap(2 * i + 1, 2 * j + 1);
        }
    }
}

const TWIDDLE_TILE: usize = 16;

#[inline]
#[verified_engine::verified]
fn fill_twiddle_tile<T: RealField>(
    step_angle: T,
    w_step_re: T,
    w_step_im: T,
    j_start: usize,
    tile: usize,
    tw_re: &mut [T; TWIDDLE_TILE],
    tw_im: &mut [T; TWIDDLE_TILE],
) {
    debug_assert!(tile <= TWIDDLE_TILE);
    let (mut w_im, mut w_re) = if j_start == 0 {
        (T::ZERO, T::ONE)
    } else {
        (step_angle * T::from_usize(j_start)).sin_cos()
    };
    for k in 0..tile {
        tw_re[k] = w_re;
        tw_im[k] = w_im;
        let next_re = w_re * w_step_re - w_im * w_step_im;
        w_im = w_re * w_step_im + w_im * w_step_re;
        w_re = next_re;
    }
}

#[verified_engine::verified]
fn stage_len2_complex<T: RealField>(buf: &mut [Complex<T>]) {
    debug_assert!(buf.len() >= 2 && buf.len().is_power_of_two());
    for pair in buf.as_chunks_mut::<2>().0 {
        let u = pair[0];
        let v = pair[1];
        pair[0] = Complex::new(u.re + v.re, u.im + v.im);
        pair[1] = Complex::new(u.re - v.re, u.im - v.im);
    }
}

#[verified_engine::verified]
fn stage_len4_complex<T: RealField>(buf: &mut [Complex<T>], inverse: bool) {
    debug_assert!(buf.len() >= 4 && buf.len().is_power_of_two());
    if inverse {
        for quad in buf.as_chunks_mut::<4>().0 {
            let (u0, u1, t0, t1) = (quad[0], quad[1], quad[2], quad[3]);
            quad[0] = Complex::new(u0.re + t0.re, u0.im + t0.im);
            quad[2] = Complex::new(u0.re - t0.re, u0.im - t0.im);
            quad[1] = Complex::new(u1.re - t1.im, u1.im + t1.re);
            quad[3] = Complex::new(u1.re + t1.im, u1.im - t1.re);
        }
    } else {
        for quad in buf.as_chunks_mut::<4>().0 {
            let (u0, u1, t0, t1) = (quad[0], quad[1], quad[2], quad[3]);
            quad[0] = Complex::new(u0.re + t0.re, u0.im + t0.im);
            quad[2] = Complex::new(u0.re - t0.re, u0.im - t0.im);
            quad[1] = Complex::new(u1.re + t1.im, u1.im - t1.re);
            quad[3] = Complex::new(u1.re - t1.im, u1.im + t1.re);
        }
    }
}

#[verified_engine::verified]
fn butterflies_complex<T: RealField>(buf: &mut [Complex<T>], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two() && n >= 2);
    stage_len2_complex(buf);
    if n >= 4 {
        stage_len4_complex(buf, inverse);
    }
    let sign = if inverse { T::ONE } else { -T::ONE };
    let mut tw_re = [T::ZERO; TWIDDLE_TILE];
    let mut tw_im = [T::ZERO; TWIDDLE_TILE];
    let mut len = 8_usize;
    while len <= n {
        let half = len / 2;
        let step_angle = sign * T::TAU / T::from_usize(len);
        let (w_step_im, w_step_re) = step_angle.sin_cos();
        let tile = half.min(TWIDDLE_TILE);
        let mut j_start = 0_usize;
        while j_start < half {
            fill_twiddle_tile(
                step_angle, w_step_re, w_step_im, j_start, tile, &mut tw_re, &mut tw_im,
            );
            for chunk in buf.chunks_exact_mut(len) {
                let (lo, hi) = chunk.split_at_mut(half);
                let lo_tile = &mut lo[j_start..j_start + tile];
                let hi_tile = &mut hi[j_start..j_start + tile];
                for ((u, t), (&wr, &wi)) in lo_tile
                    .iter_mut()
                    .zip(hi_tile.iter_mut())
                    .zip(tw_re[..tile].iter().zip(&tw_im[..tile]))
                {
                    let (ur, ui) = (u.re, u.im);
                    let (tr, ti) = (t.re, t.im);
                    let vr = tr * wr - ti * wi;
                    let vi = tr * wi + ti * wr;
                    *u = Complex::new(ur + vr, ui + vi);
                    *t = Complex::new(ur - vr, ui - vi);
                }
            }
            j_start += tile;
        }
        len <<= 1;
    }
}

#[verified_engine::verified]
fn stage_len2_interleaved<T: RealField>(buf: &mut [T]) {
    debug_assert!(buf.len() >= 4 && buf.len().is_multiple_of(4));
    for pair in buf.as_chunks_mut::<4>().0 {
        let (ur, ui, vr, vi) = (pair[0], pair[1], pair[2], pair[3]);
        pair[0] = ur + vr;
        pair[1] = ui + vi;
        pair[2] = ur - vr;
        pair[3] = ui - vi;
    }
}

#[verified_engine::verified]
fn stage_len4_interleaved<T: RealField>(buf: &mut [T], inverse: bool) {
    debug_assert!(buf.len() >= 8 && buf.len().is_multiple_of(8));
    if inverse {
        for q in buf.as_chunks_mut::<8>().0 {
            let (u0r, u0i, u1r, u1i) = (q[0], q[1], q[2], q[3]);
            let (t0r, t0i, t1r, t1i) = (q[4], q[5], q[6], q[7]);
            q[0] = u0r + t0r;
            q[1] = u0i + t0i;
            q[4] = u0r - t0r;
            q[5] = u0i - t0i;
            q[2] = u1r - t1i;
            q[3] = u1i + t1r;
            q[6] = u1r + t1i;
            q[7] = u1i - t1r;
        }
    } else {
        for q in buf.as_chunks_mut::<8>().0 {
            let (u0r, u0i, u1r, u1i) = (q[0], q[1], q[2], q[3]);
            let (t0r, t0i, t1r, t1i) = (q[4], q[5], q[6], q[7]);
            q[0] = u0r + t0r;
            q[1] = u0i + t0i;
            q[4] = u0r - t0r;
            q[5] = u0i - t0i;
            q[2] = u1r + t1i;
            q[3] = u1i - t1r;
            q[6] = u1r - t1i;
            q[7] = u1i + t1r;
        }
    }
}

#[verified_engine::verified]
fn butterflies_interleaved<T: RealField>(buf: &mut [T], n: usize, inverse: bool) {
    debug_assert!(n.is_power_of_two() && n >= 2 && buf.len() >= 2 * n);
    let slice = &mut buf[..2 * n];
    stage_len2_interleaved(slice);
    if n >= 4 {
        stage_len4_interleaved(slice, inverse);
    }
    let sign = if inverse { T::ONE } else { -T::ONE };
    let mut tw_re = [T::ZERO; TWIDDLE_TILE];
    let mut tw_im = [T::ZERO; TWIDDLE_TILE];
    let mut len = 8_usize;
    while len <= n {
        let half = len / 2;
        let step_angle = sign * T::TAU / T::from_usize(len);
        let (w_step_im, w_step_re) = step_angle.sin_cos();
        let tile = half.min(TWIDDLE_TILE);
        let mut j_start = 0_usize;
        while j_start < half {
            fill_twiddle_tile(
                step_angle, w_step_re, w_step_im, j_start, tile, &mut tw_re, &mut tw_im,
            );
            for chunk in slice.chunks_exact_mut(2 * len) {
                let (lo, hi) = chunk.split_at_mut(2 * half);
                let lo_tile = &mut lo[2 * j_start..2 * (j_start + tile)];
                let hi_tile = &mut hi[2 * j_start..2 * (j_start + tile)];
                for ((u, t), (&wr, &wi)) in lo_tile
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(hi_tile.as_chunks_mut::<2>().0.iter_mut())
                    .zip(tw_re[..tile].iter().zip(&tw_im[..tile]))
                {
                    let (ur, ui) = (u[0], u[1]);
                    let (tr, ti) = (t[0], t[1]);
                    let vr = tr * wr - ti * wi;
                    let vi = tr * wi + ti * wr;
                    u[0] = ur + vr;
                    u[1] = ui + vi;
                    t[0] = ur - vr;
                    t[1] = ui - vi;
                }
            }
            j_start += tile;
        }
        len <<= 1;
    }
}

/// In-place iterative radix-2 Cooley-Tukey 1D FFT/IFFT over `buf` ($N = 2^p$).
///
/// When `inverse && normalize`, scales output by $1/N$.
#[verified_engine::verified]
pub fn try_fft_radix2_raw_inplace<T: RealField>(
    buf: &mut [Complex<T>],
    inverse: bool,
    normalize: bool,
) -> Result<(), SpectralError> {
    let n = buf.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if !n.is_power_of_two() {
        return Err(SpectralError::NonPowerOfTwo { length: n });
    }
    if n > 1 {
        bit_reverse_complex(buf);
        butterflies_complex(buf, inverse);
        if inverse && normalize {
            let inv_n = T::ONE / T::from_usize(n);
            for z in buf.iter_mut() {
                z.re *= inv_n;
                z.im *= inv_n;
            }
        }
    }
    debug_assert!(n.is_power_of_two());
    Ok(())
}

/// Forward in-place radix-2 1D FFT ($X_k = \sum_{n=0}^{N-1} x_n e^{-2\pi i k n / N}$, $N = 2^p$).
#[inline]
#[verified_engine::verified]
pub fn try_fft_radix2_inplace<T: RealField>(buf: &mut [Complex<T>]) -> Result<(), SpectralError> {
    try_fft_radix2_raw_inplace(buf, false, false)
}

/// Normalized inverse in-place radix-2 1D IFFT ($x_n = \frac{1}{N}\sum_{k=0}^{N-1} X_k e^{+2\pi i k n / N}$).
#[inline]
#[verified_engine::verified]
pub fn try_ifft_radix2_inplace<T: RealField>(buf: &mut [Complex<T>]) -> Result<(), SpectralError> {
    try_fft_radix2_raw_inplace(buf, true, true)
}

/// In-place iterative radix-2 1D FFT/IFFT over interleaved `[re_0, im_0, ..., re_{n-1}, im_{n-1}]`.
///
/// Scales by $1/N$ when `inverse && normalize`.
#[verified_engine::verified]
pub fn try_fft_radix2_interleaved_raw_inplace<T: RealField>(
    buf: &mut [T],
    n: usize,
    inverse: bool,
    normalize: bool,
) -> Result<(), SpectralError> {
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if !n.is_power_of_two() {
        return Err(SpectralError::NonPowerOfTwo { length: n });
    }
    let req = n.checked_mul(2).ok_or(SpectralError::ArithmeticOverflow)?;
    if buf.len() < req {
        return Err(SpectralError::BufferLengthMismatch {
            expected: req,
            actual: buf.len(),
        });
    }
    if n > 1 {
        let slice = &mut buf[..req];
        bit_reverse_interleaved(slice, n);
        butterflies_interleaved(slice, n, inverse);
        if inverse && normalize {
            let inv_n = T::ONE / T::from_usize(n);
            for v in slice.iter_mut() {
                *v *= inv_n;
            }
        }
    }
    debug_assert!(buf.len() >= req && n.is_power_of_two());
    Ok(())
}

/// Forward/normalized-inverse radix-2 1D FFT over interleaved `[re, im]` slice `buf` (`len >= 2 * n`).
#[inline]
#[verified_engine::verified]
pub fn try_fft_radix2_interleaved_inplace<T: RealField>(
    buf: &mut [T],
    n: usize,
    inverse: bool,
) -> Result<(), SpectralError> {
    try_fft_radix2_interleaved_raw_inplace(buf, n, inverse, true)
}
