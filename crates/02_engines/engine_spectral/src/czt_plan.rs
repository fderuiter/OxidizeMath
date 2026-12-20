// [cite:engine_spectral]
//! Reusable Bluestein Chirp Z-Transform (CZT) plans with precomputed forward-FFT convolution
//! kernels and pre/post chirp tables.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;

use crate::czt::{czt_conv_len, spiral_chirp_half_power};
use crate::error::SpectralError;
use crate::radix2::try_fft_radix2_interleaved_raw_inplace;
use math_memory::SolverWorkspace;
use math_scalars::{Complex, RealField};

/// Minimum scalar buffer length (`T` elements) required to back a [`CztPlanRef`] for `n` input
/// samples and `m` output bins (`2 * (L + n + m)` where `L = next_pow2(n + m - 1)`).
#[verified_engine::verified]
pub fn czt_plan_storage_len(n: usize, m: usize) -> Result<usize, SpectralError> {
    if n == 0 || m == 0 {
        return Err(SpectralError::EmptyInput);
    }
    let l = czt_conv_len(n, m)?;
    l.checked_add(n)
        .and_then(|s| s.checked_add(m))
        .and_then(|s| s.checked_mul(2))
        .ok_or(SpectralError::ArithmeticOverflow)
}

/// Minimum byte capacity required in [`SolverWorkspace`] to execute a [`CztPlanRef`] (or
/// `CztPlan` when the `alloc` feature is enabled) for `n` input samples and `m` output bins.
#[must_use]
#[verified_engine::verified]
pub fn czt_plan_workspace_bytes<T: RealField>(n: usize, m: usize) -> usize {
    if n == 0 || m == 0 {
        return 0;
    }
    let Ok(l) = czt_conv_len(n, m) else {
        return usize::MAX;
    };
    l.saturating_mul(2)
        .saturating_mul(core::mem::size_of::<T>())
        .saturating_add(2 * core::mem::align_of::<T>())
}

#[inline]
#[verified_engine::verified]
fn veltkamp_split<T: RealField>(x: T) -> (T, T) {
    let split = if core::mem::size_of::<T>() >= 8 {
        T::from_f64(134_217_729.0)
    } else {
        T::from_f64(4_097.0)
    };
    let t = split * x;
    let hi = t - (t - x);
    let lo = x - hi;
    (hi, lo)
}

#[inline]
#[verified_engine::verified]
fn reduced_quadratic_phasor<T: RealField>(half_phi: T, idx: usize) -> (T, T) {
    let p = T::from_usize(idx);
    let p2 = p * p;
    let (phi_hi, phi_lo) = veltkamp_split(half_phi);
    let (tau_hi, tau_lo) = veltkamp_split(T::TAU);
    let prod_hi = phi_hi * p2;
    let q = (prod_hi / T::TAU).round();
    let angle = ((prod_hi - q * tau_hi) - q * tau_lo) + phi_lo * p2;
    let (s, c) = angle.sin_cos();
    (c, s)
}

#[verified_engine::verified]
fn fill_plan_kernel_exact<T: RealField>(
    b: &mut [T],
    n: usize,
    m: usize,
    l: usize,
    r: T,
    phi: T,
    unit_w: bool,
) {
    debug_assert!(b.len() >= 2 * l && l >= n + m - 1);
    b[0] = T::ONE;
    let limit = m.max(n);
    let neg_half_phi = -T::from_f64(0.5) * phi;
    for idx in 1..limit {
        let (vr, vi) = if unit_w {
            reduced_quadratic_phasor(neg_half_phi, idx)
        } else {
            spiral_chirp_half_power(r, phi, idx, true)
        };
        if idx < m {
            b[2 * idx] = vr;
            b[2 * idx + 1] = vi;
        }
        if idx < n {
            let wrap = 2 * (l - idx);
            b[wrap] = vr;
            b[wrap + 1] = vi;
        }
    }
}

#[verified_engine::verified]
fn fill_pre_chirp_table<T: RealField>(
    dst: &mut [T],
    n: usize,
    polar_a: (T, T, bool),
    polar_w: (T, T, bool),
) {
    let (rho, theta, unit_a) = polar_a;
    let (r, phi, unit_w) = polar_w;
    debug_assert!(dst.len() >= 2 * n);
    let half_phi = T::from_f64(0.5) * phi;
    for idx in 0..n {
        let p = T::from_usize(idx);
        let (fr, fi) = if unit_a && unit_w {
            let (vr, vi) = reduced_quadratic_phasor(half_phi, idx);
            let (sa, ca) = (-theta * p).sin_cos();
            (ca * vr - sa * vi, ca * vi + sa * vr)
        } else {
            let a_mag = if unit_a { T::ONE } else { rho.powf(-p) };
            let (sa, ca) = (-theta * p).sin_cos();
            let (ar, ai) = (a_mag * ca, a_mag * sa);
            let (vr, vi) = spiral_chirp_half_power(r, phi, idx, false);
            (ar * vr - ai * vi, ar * vi + ai * vr)
        };
        dst[2 * idx] = fr;
        dst[2 * idx + 1] = fi;
    }
}

#[verified_engine::verified]
fn fill_post_chirp_table<T: RealField>(dst: &mut [T], m: usize, r: T, phi: T, unit_w: bool) {
    debug_assert!(dst.len() >= 2 * m);
    let half_phi = T::from_f64(0.5) * phi;
    for k in 0..m {
        let (vr, vi) = if unit_w {
            reduced_quadratic_phasor(half_phi, k)
        } else {
            spiral_chirp_half_power(r, phi, k, false)
        };
        dst[2 * k] = vr;
        dst[2 * k + 1] = vi;
    }
}

#[verified_engine::verified]
fn init_plan_storage<T: RealField>(
    n: usize,
    m: usize,
    a_start: Complex<T>,
    w_step: Complex<T>,
    storage: &mut [T],
) -> Result<usize, SpectralError> {
    let required = czt_plan_storage_len(n, m)?;
    if storage.len() < required {
        return Err(SpectralError::BufferLengthMismatch {
            expected: required,
            actual: storage.len(),
        });
    }
    if !a_start.re.is_finite()
        || !a_start.im.is_finite()
        || !w_step.re.is_finite()
        || !w_step.im.is_finite()
    {
        return Err(SpectralError::NonFiniteInput);
    }
    let (rho, r) = (a_start.re.hypot(a_start.im), w_step.re.hypot(w_step.im));
    if rho <= T::ZERO || r <= T::ZERO {
        return Err(SpectralError::InvalidParameter);
    }
    let (theta, phi) = (a_start.im.atan2(a_start.re), w_step.im.atan2(w_step.re));
    let unit_a = (rho - T::ONE).abs() <= T::EPSILON;
    let unit_w = (r - T::ONE).abs() <= T::EPSILON;

    let l = czt_conv_len(n, m)?;
    let (kernel_fft, rest) = storage[..required].split_at_mut(2 * l);
    let (pre_chirp, post_chirp) = rest.split_at_mut(2 * n);
    kernel_fft.fill(T::ZERO);
    fill_plan_kernel_exact(kernel_fft, n, m, l, r, phi, unit_w);
    try_fft_radix2_interleaved_raw_inplace(kernel_fft, l, false, false)?;
    fill_pre_chirp_table(pre_chirp, n, (rho, theta, unit_a), (r, phi, unit_w));
    fill_post_chirp_table(post_chirp, m, r, phi, unit_w);
    debug_assert!(l >= n + m - 1 && l.is_power_of_two());
    Ok(l)
}

/// Borrowed `#![no_std]` Chirp Z-Transform plan over caller-provided table storage.
///
/// Precomputes the length-$L$ forward-FFT Bluestein convolution kernel and the pre/post chirp
/// tables once for a fixed `(n, m, a_start, w_step)` grid, reducing each [`Self::execute`] call
/// to two radix-2 FFTs (1 forward + 1 inverse) and zero trigonometric evaluations.
#[derive(Debug, Clone, Copy)]
pub struct CztPlanRef<'a, T: RealField> {
    n: usize,
    m: usize,
    l: usize,
    kernel_fft: &'a [T],
    pre_chirp: &'a [T],
    post_chirp: &'a [T],
}

impl<'a, T: RealField> CztPlanRef<'a, T> {
    /// Initializes a reusable CZT plan inside caller-provided `storage` (length at least
    /// [`czt_plan_storage_len`]`(n, m)`).
    #[verified_engine::verified]
    pub fn try_new(
        n: usize,
        m: usize,
        a_start: Complex<T>,
        w_step: Complex<T>,
        storage: &'a mut [T],
    ) -> Result<Self, SpectralError> {
        let l = init_plan_storage(n, m, a_start, w_step, storage)?;
        let required = 2 * (l + n + m);
        let (kernel_fft, rest) = storage[..required].split_at(2 * l);
        let (pre_chirp, post_chirp) = rest.split_at(2 * n);
        Ok(Self {
            n,
            m,
            l,
            kernel_fft,
            pre_chirp,
            post_chirp,
        })
    }

    /// Expected input signal length $N$.
    #[must_use]
    #[inline]
    pub fn input_len(&self) -> usize {
        self.n
    }

    /// Expected output spectrum length $M$.
    #[must_use]
    #[inline]
    pub fn output_len(&self) -> usize {
        self.m
    }

    /// Minimum byte capacity required in [`SolverWorkspace`] for [`Self::execute`].
    #[must_use]
    #[inline]
    pub fn workspace_bytes(&self) -> usize {
        czt_plan_workspace_bytes::<T>(self.n, self.m)
    }

    /// Evaluates the planned CZT on `signal` into `output` using `ws` as zero-allocation scratch.
    #[verified_engine::verified]
    pub fn execute<W: SolverWorkspace + ?Sized>(
        &self,
        signal: &[Complex<T>],
        output: &mut [Complex<T>],
        ws: &mut W,
    ) -> Result<(), SpectralError> {
        if signal.len() != self.n {
            return Err(SpectralError::BufferLengthMismatch {
                expected: self.n,
                actual: signal.len(),
            });
        }
        if output.len() != self.m {
            return Err(SpectralError::BufferLengthMismatch {
                expected: self.m,
                actual: output.len(),
            });
        }
        let mut cur = ws.cursor();
        let a = cur.alloc_slice::<T>(2 * self.l)?;
        for (idx, x) in signal.iter().enumerate() {
            let (fr, fi) = (self.pre_chirp[2 * idx], self.pre_chirp[2 * idx + 1]);
            a[2 * idx] = x.re * fr - x.im * fi;
            a[2 * idx + 1] = x.re * fi + x.im * fr;
        }
        try_fft_radix2_interleaved_raw_inplace(a, self.l, false, false)?;
        for (ab, kb) in a
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(self.kernel_fft.as_chunks::<2>().0.iter())
        {
            let (ar, ai) = (ab[0], ab[1]);
            let (br, bi) = (kb[0], kb[1]);
            ab[0] = ar * br - ai * bi;
            ab[1] = ar * bi + ai * br;
        }
        try_fft_radix2_interleaved_raw_inplace(a, self.l, true, true)?;
        for (dst, (ab, pb)) in output.iter_mut().zip(
            a.as_chunks::<2>()
                .0
                .iter()
                .zip(self.post_chirp.as_chunks::<2>().0.iter()),
        ) {
            let (cr, ci) = (ab[0], ab[1]);
            let (vr, vi) = (pb[0], pb[1]);
            dst.re = cr * vr - ci * vi;
            dst.im = cr * vi + ci * vr;
        }
        debug_assert!(self.l >= self.n + self.m - 1 && self.l.is_power_of_two());
        Ok(())
    }
}

/// Heap-backed reusable Bluestein Chirp Z-Transform plan (`#[cfg(feature = "alloc")]`).
///
/// Stores the precomputed forward-FFT kernel and pre/post chirp tables in a single contiguous
/// allocation and executes transforms with zero dynamic heap allocations via caller-provided
/// [`SolverWorkspace`] scratch buffers.
#[cfg(feature = "alloc")]
#[derive(Debug, Clone)]
pub struct CztPlan<T: RealField> {
    n: usize,
    m: usize,
    l: usize,
    storage: Vec<T>,
}

#[cfg(feature = "alloc")]
impl<T: RealField> CztPlan<T> {
    /// Allocates and precomputes a reusable CZT plan for `(n, m, a_start, w_step)`.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn try_new(
        n: usize,
        m: usize,
        a_start: Complex<T>,
        w_step: Complex<T>,
    ) -> Result<Self, SpectralError> {
        let len = czt_plan_storage_len(n, m)?;
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(len)
            .map_err(|_| SpectralError::ArithmeticOverflow)?;
        storage.resize(len, T::ZERO);
        let l = init_plan_storage(n, m, a_start, w_step, &mut storage)?;
        Ok(Self { n, m, l, storage })
    }

    /// Borrows this plan as a `#![no_std]` [`CztPlanRef`].
    #[must_use]
    #[inline]
    pub fn as_ref(&self) -> CztPlanRef<'_, T> {
        let (kernel_fft, rest) = self.storage.split_at(2 * self.l);
        let (pre_chirp, post_chirp) = rest.split_at(2 * self.n);
        CztPlanRef {
            n: self.n,
            m: self.m,
            l: self.l,
            kernel_fft,
            pre_chirp,
            post_chirp,
        }
    }

    /// Expected input signal length $N$.
    #[must_use]
    #[inline]
    pub fn input_len(&self) -> usize {
        self.n
    }

    /// Expected output spectrum length $M$.
    #[must_use]
    #[inline]
    pub fn output_len(&self) -> usize {
        self.m
    }

    /// Minimum byte capacity required in [`SolverWorkspace`] for [`Self::execute`].
    #[must_use]
    #[inline]
    pub fn workspace_bytes(&self) -> usize {
        czt_plan_workspace_bytes::<T>(self.n, self.m)
    }

    /// Evaluates the planned CZT on `signal` into `output` using `ws` as zero-allocation scratch.
    #[inline]
    #[verified_engine::verified]
    pub fn execute<W: SolverWorkspace + ?Sized>(
        &self,
        signal: &[Complex<T>],
        output: &mut [Complex<T>],
        ws: &mut W,
    ) -> Result<(), SpectralError> {
        self.as_ref().execute(signal, output, ws)
    }
}
