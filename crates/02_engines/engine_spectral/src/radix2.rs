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

#[verified_engine::verified]
fn butterflies_complex<T: RealField>(buf: &mut [Complex<T>], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let sign = if inverse { T::ONE } else { -T::ONE };
    let mut len = 2_usize;
    while len <= n {
        let half = len / 2;
        let step_angle = sign * T::TAU / T::from_usize(len);
        let (step_sin, step_cos) = step_angle.sin_cos();
        let w_step = Complex::new(step_cos, step_sin);
        let mut base = 0_usize;
        while base < n {
            let mut w = Complex::new(T::ONE, T::ZERO);
            for j in 0..half {
                if (j & 63) == 63 {
                    let exact = step_angle * T::from_usize(j);
                    let (s, c) = exact.sin_cos();
                    w = Complex::new(c, s);
                }
                let u = buf[base + j];
                let t = buf[base + j + half];
                let v = Complex::new(t.re * w.re - t.im * w.im, t.re * w.im + t.im * w.re);
                buf[base + j] = Complex::new(u.re + v.re, u.im + v.im);
                buf[base + j + half] = Complex::new(u.re - v.re, u.im - v.im);
                w = Complex::new(
                    w.re * w_step.re - w.im * w_step.im,
                    w.re * w_step.im + w.im * w_step.re,
                );
            }
            base += len;
        }
        len <<= 1;
    }
}

#[verified_engine::verified]
fn butterflies_interleaved<T: RealField>(buf: &mut [T], n: usize, inverse: bool) {
    debug_assert!(n.is_power_of_two() && buf.len() >= 2 * n);
    let sign = if inverse { T::ONE } else { -T::ONE };
    let mut len = 2_usize;
    while len <= n {
        let half = len / 2;
        let step_angle = sign * T::TAU / T::from_usize(len);
        let (w_step_im, w_step_re) = step_angle.sin_cos();
        let mut base = 0_usize;
        while base < n {
            let (mut w_re, mut w_im) = (T::ONE, T::ZERO);
            for j in 0..half {
                if (j & 63) == 63 {
                    let (s, c) = (step_angle * T::from_usize(j)).sin_cos();
                    w_re = c;
                    w_im = s;
                }
                let i0 = 2 * (base + j);
                let i1 = 2 * (base + j + half);
                let (u_re, u_im) = (buf[i0], buf[i0 + 1]);
                let v_re = buf[i1] * w_re - buf[i1 + 1] * w_im;
                let v_im = buf[i1] * w_im + buf[i1 + 1] * w_re;
                buf[i0] = u_re + v_re;
                buf[i0 + 1] = u_im + v_im;
                buf[i1] = u_re - v_re;
                buf[i1 + 1] = u_im - v_im;
                let next_re = w_re * w_step_re - w_im * w_step_im;
                w_im = w_re * w_step_im + w_im * w_step_re;
                w_re = next_re;
            }
            base += len;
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
