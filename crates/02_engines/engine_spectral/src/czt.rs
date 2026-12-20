// [cite:engine_spectral]
//! Arbitrary-spiral and zoom-band Bluestein Chirp Z-Transforms (CZT) over [`SolverWorkspace`]
//! scratch buffers (Rabiner, Schafer & Rader, 1969).

use crate::error::SpectralError;
use crate::radix2::try_fft_radix2_interleaved_raw_inplace;
use math_memory::SolverWorkspace;
use math_scalars::{Complex, RealField};

#[cfg(feature = "alloc")]
pub use crate::czt_plan::CztPlan;
pub use crate::czt_plan::{CztPlanRef, czt_plan_storage_len, czt_plan_workspace_bytes};

#[inline]
pub(crate) fn czt_conv_len(n: usize, m: usize) -> Result<usize, SpectralError> {
    n.checked_add(m)
        .and_then(|s| s.checked_sub(1))
        .and_then(usize::checked_next_power_of_two)
        .ok_or(SpectralError::ArithmeticOverflow)
}

/// Minimum byte capacity required in [`SolverWorkspace`] for [`try_czt`] or [`try_czt_zoom_band`]
/// with `n` input samples and `m` output bins.
#[must_use]
#[verified_engine::verified]
pub fn czt_workspace_bytes<T: RealField>(n: usize, m: usize) -> usize {
    if n == 0 || m == 0 {
        return 0;
    }
    let Ok(l) = czt_conv_len(n, m) else {
        return usize::MAX;
    };
    l.saturating_mul(4)
        .saturating_mul(core::mem::size_of::<T>())
        .saturating_add(3 * core::mem::align_of::<T>())
}

const CHIRP_REANCHOR_STRIDE: usize = 16;

/// Second-difference phasor recurrence for unit-circle Bluestein chirps $v_p = e^{i \beta p^2}$.
struct UnitChirpRecurrence<T: RealField> {
    half_phi: T,
    v: (T, T),
    delta: (T, T),
    step2: (T, T),
    idx: usize,
}

impl<T: RealField> UnitChirpRecurrence<T> {
    #[inline]
    #[verified_engine::verified]
    fn new(half_phi: T) -> Self {
        let (s1, c1) = half_phi.sin_cos();
        let (s2, c2) = (half_phi + half_phi).sin_cos();
        debug_assert!(c1.is_finite() && s1.is_finite());
        Self {
            half_phi,
            v: (T::ONE, T::ZERO),
            delta: (c1, s1),
            step2: (c2, s2),
            idx: 0,
        }
    }

    #[inline]
    #[verified_engine::verified]
    fn next_phasor(&mut self) -> (T, T) {
        let out = self.v;
        self.idx += 1;
        if self.idx.is_multiple_of(CHIRP_REANCHOR_STRIDE) {
            let p = T::from_usize(self.idx);
            let (sv, cv) = (self.half_phi * p * p).sin_cos();
            let (sd, cd) = (self.half_phi * T::from_usize(2 * self.idx + 1)).sin_cos();
            self.v = (cv, sv);
            self.delta = (cd, sd);
        } else {
            let (vr, vi) = self.v;
            let (dr, di) = self.delta;
            self.v = (vr * dr - vi * di, vr * di + vi * dr);
            let (sr, si) = self.step2;
            self.delta = (dr * sr - di * si, dr * si + di * sr);
        }
        debug_assert!(self.v.0.is_finite() && self.v.1.is_finite());
        out
    }
}

/// First-difference phasor recurrence for unit-circle $e^{i \omega n}$ with periodic re-anchoring.
struct UnitLinearRecurrence<T: RealField> {
    omega: T,
    val: (T, T),
    step: (T, T),
    idx: usize,
}

impl<T: RealField> UnitLinearRecurrence<T> {
    #[inline]
    #[verified_engine::verified]
    fn new(omega: T) -> Self {
        let (s, c) = omega.sin_cos();
        debug_assert!(c.is_finite() && s.is_finite());
        Self {
            omega,
            val: (T::ONE, T::ZERO),
            step: (c, s),
            idx: 0,
        }
    }

    #[inline]
    #[verified_engine::verified]
    fn next_phasor(&mut self) -> (T, T) {
        let out = self.val;
        self.idx += 1;
        if self.idx.is_multiple_of(CHIRP_REANCHOR_STRIDE) {
            let (s, c) = (self.omega * T::from_usize(self.idx)).sin_cos();
            self.val = (c, s);
        } else {
            let (vr, vi) = self.val;
            let (sr, si) = self.step;
            self.val = (vr * sr - vi * si, vr * si + vi * sr);
        }
        debug_assert!(self.val.0.is_finite() && self.val.1.is_finite());
        out
    }
}

#[inline]
#[verified_engine::verified]
pub(crate) fn spiral_chirp_half_power<T: RealField>(
    r: T,
    phi: T,
    p: usize,
    invert: bool,
) -> (T, T) {
    debug_assert!(r > T::ZERO);
    let half_p2 = T::from_f64(0.5) * T::from_usize(p) * T::from_usize(p);
    let mag = if (r - T::ONE).abs() <= T::EPSILON {
        T::ONE
    } else if invert {
        r.powf(-half_p2)
    } else {
        r.powf(half_p2)
    };
    let angle = if invert {
        -phi * half_p2
    } else {
        phi * half_p2
    };
    let (s, c) = angle.sin_cos();
    (mag * c, mag * s)
}

#[verified_engine::verified]
fn fill_czt_kernel<T: RealField>(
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
    if unit_w {
        let mut chirp = UnitChirpRecurrence::new(-T::from_f64(0.5) * phi);
        let _ = chirp.next_phasor();
        for idx in 1..limit {
            let (vr, vi) = chirp.next_phasor();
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
        return;
    }
    for idx in 1..limit {
        let (vr, vi) = spiral_chirp_half_power(r, phi, idx, true);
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
fn fill_czt_input<T: RealField>(
    signal: &[Complex<T>],
    a: &mut [T],
    polar_a: (T, T, bool),
    polar_w: (T, T, bool),
) {
    let (rho, theta, unit_a) = polar_a;
    let (r, phi, unit_w) = polar_w;
    debug_assert!(a.len() >= 2 * signal.len());
    if unit_a && unit_w {
        let mut a_rec = UnitLinearRecurrence::new(-theta);
        let mut w_rec = UnitChirpRecurrence::new(T::from_f64(0.5) * phi);
        for (idx, x) in signal.iter().enumerate() {
            let (ar, ai) = a_rec.next_phasor();
            let (vr, vi) = w_rec.next_phasor();
            let (fr, fi) = (ar * vr - ai * vi, ar * vi + ai * vr);
            a[2 * idx] = x.re * fr - x.im * fi;
            a[2 * idx + 1] = x.re * fi + x.im * fr;
        }
        return;
    }
    for (idx, x) in signal.iter().enumerate() {
        let a_mag = if unit_a {
            T::ONE
        } else {
            rho.powf(-T::from_usize(idx))
        };
        let (sa, ca) = (-theta * T::from_usize(idx)).sin_cos();
        let (ar, ai) = (a_mag * ca, a_mag * sa);
        let (vr, vi) = spiral_chirp_half_power(r, phi, idx, false);
        let (fr, fi) = (ar * vr - ai * vi, ar * vi + ai * vr);
        a[2 * idx] = x.re * fr - x.im * fi;
        a[2 * idx + 1] = x.re * fi + x.im * fr;
    }
}

#[verified_engine::verified]
fn apply_czt_post_chirp<T: RealField>(
    a: &[T],
    output: &mut [Complex<T>],
    r: T,
    phi: T,
    unit_w: bool,
) {
    debug_assert!(a.len() >= 2 * output.len());
    if unit_w {
        let mut chirp = UnitChirpRecurrence::new(T::from_f64(0.5) * phi);
        for (k, dst) in output.iter_mut().enumerate() {
            let (vr, vi) = chirp.next_phasor();
            let (cr, ci) = (a[2 * k], a[2 * k + 1]);
            dst.re = cr * vr - ci * vi;
            dst.im = cr * vi + ci * vr;
        }
        return;
    }
    for (k, dst) in output.iter_mut().enumerate() {
        let (vr, vi) = spiral_chirp_half_power(r, phi, k, false);
        let (cr, ci) = (a[2 * k], a[2 * k + 1]);
        dst.re = cr * vr - ci * vi;
        dst.im = cr * vi + ci * vr;
    }
}

#[verified_engine::verified]
fn convolve_czt_interleaved<T: RealField>(
    a: &mut [T],
    b: &mut [T],
    l: usize,
) -> Result<(), SpectralError> {
    debug_assert!(l.is_power_of_two() && a.len() >= 2 * l && b.len() >= 2 * l);
    try_fft_radix2_interleaved_raw_inplace(a, l, false, false)?;
    try_fft_radix2_interleaved_raw_inplace(b, l, false, false)?;
    for idx in 0..l {
        let (ar, ai) = (a[2 * idx], a[2 * idx + 1]);
        let (br, bi) = (b[2 * idx], b[2 * idx + 1]);
        a[2 * idx] = ar * br - ai * bi;
        a[2 * idx + 1] = ar * bi + ai * br;
    }
    try_fft_radix2_interleaved_raw_inplace(a, l, true, true)
}

/// Evaluates the general $M$-point Bluestein Chirp Z-Transform along $z_k = A W^{-k}$:
/// $$X_k = \sum_{n=0}^{N-1} x_n\, A^{-n}\, W^{n k}, \quad k = 0, \dots, M - 1.$$
///
/// ## Mathematical Formulation
/// Uses Bluestein's identity $n k = \frac{1}{2}\bigl(n^2 + k^2 - (k - n)^2\bigr)$ with exact polar
/// decomposition $W = r e^{i\phi}$ so $v(n)\,v(k-n)^{-1}\,v(k) = W^{nk}$ holds without square-root
/// branch discontinuities, reducing the $M$-bin spiral evaluation to a single radix-2 FFT convolution
/// of length $L = \operatorname{next\_pow2}(N + M - 1)$.
///
/// ## Complexity
/// - **Time**: $\mathcal{O}((N + M) \log(N + M))$.
/// - **Space**: $4 L \operatorname{sizeof}(T)$ scratch bytes carved from `ws`.
///
/// ## Error Bounds & Conditioning
/// On the unit circle ($|A| = |W| = 1$), backward error is $\mathcal{O}(\varepsilon \log(N + M))$;
/// off the unit circle ($|W| \ne 1$), exponential scaling $|W|^{nk}$ governs conditioning.
///
/// # Examples
/// ```rust
/// use engine_spectral::{czt_workspace_bytes, try_czt};
/// use math_memory::ByteArena;
/// use math_scalars::{Complex, ComplexField};
///
/// let x = [Complex::new(1.0_f64, 0.0), Complex::new(2.0, -1.0), Complex::new(-0.5, 0.25)];
/// let mut out = [Complex::new(0.0, 0.0); 3];
/// let mut buf = [0u8; 2048];
/// let mut ws = ByteArena::new(&mut buf);
/// let ang = -core::f64::consts::TAU / 3.0;
/// let (s, c) = <f64 as ComplexField>::sin_cos(ang);
/// try_czt(&x, Complex::new(1.0, 0.0), Complex::new(c, s), &mut out, &mut ws).unwrap();
/// ```
#[verified_engine::verified]
pub fn try_czt<T: RealField, W: SolverWorkspace + ?Sized>(
    signal: &[Complex<T>],
    a_start: Complex<T>,
    w_step: Complex<T>,
    output: &mut [Complex<T>],
    ws: &mut W,
) -> Result<(), SpectralError> {
    let (n, m) = (signal.len(), output.len());
    if n == 0 || m == 0 {
        return Err(SpectralError::EmptyInput);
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
    let mut cur = ws.cursor();
    let a = cur.alloc_slice::<T>(2 * l)?;
    let b = cur.alloc_slice::<T>(2 * l)?;

    fill_czt_kernel(b, n, m, l, r, phi, unit_w);
    fill_czt_input(signal, a, (rho, theta, unit_a), (r, phi, unit_w));
    convolve_czt_interleaved(a, b, l)?;
    apply_czt_post_chirp(a, output, r, phi, unit_w);
    debug_assert!(l >= n + m - 1 && l.is_power_of_two());
    Ok(())
}

/// Evaluates an $M$-bin unit-circle zoom spectrum over $[f_{\text{start}}, f_{\text{start}} + B)$
/// at spacing $\Delta f = B / M$:
/// $$X_k = \sum_{n=0}^{N-1} x_n\, \exp\!\left(-2\pi i n \frac{f_{\text{start}} + k\,\Delta f}{f_s}\right), \quad k = 0, \dots, M-1.$$
#[verified_engine::verified]
pub fn try_czt_zoom_band<T: RealField, W: SolverWorkspace + ?Sized>(
    signal: &[Complex<T>],
    start_freq: T,
    bandwidth: T,
    sample_rate: T,
    output: &mut [Complex<T>],
    ws: &mut W,
) -> Result<(), SpectralError> {
    let n = signal.len();
    let m = output.len();
    if n == 0 || m == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if !start_freq.is_finite() || !bandwidth.is_finite() || !sample_rate.is_finite() {
        return Err(SpectralError::NonFiniteInput);
    }
    if sample_rate <= T::ZERO || bandwidth <= T::ZERO {
        return Err(SpectralError::InvalidParameter);
    }
    let omega_0 = T::TAU * start_freq / sample_rate;
    let delta_omega = T::TAU * bandwidth / (sample_rate * T::from_usize(m));
    let (s0, c0) = omega_0.sin_cos();
    let (sd, cd) = (-delta_omega).sin_cos();
    debug_assert!(sample_rate > T::ZERO && bandwidth > T::ZERO);
    try_czt(
        signal,
        Complex::new(c0, s0),
        Complex::new(cd, sd),
        output,
        ws,
    )
}
