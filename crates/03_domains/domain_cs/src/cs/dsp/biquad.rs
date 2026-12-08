// [cite:cs]
//! Audio EQ Cookbook second-order IIR biquads (`BiquadFilter`) and cascaded Butterworth IIR filters (`ButterworthIir`).

use crate::error::DspError;
use core::f64::consts::PI;
use math_scalars::Complex64;

/// Second-order IIR biquad filter (Direct Form II Transposed) following the W3C Audio EQ Cookbook.
///
/// ## Mathematical Formulation
/// Implements the normalized transfer function
/// $$H(z) = \frac{b_0 + b_1 z^{-1} + b_2 z^{-2}}{1 + a_1 z^{-1} + a_2 z^{-2}},$$
/// evaluated per sample via $y_n = b_0 x_n + z_1$, $z_1 \leftarrow b_1 x_n - a_1 y_n + z_2$,
/// $z_2 \leftarrow b_2 x_n - a_2 y_n$.
///
/// Reference: Bristow-Johnson (2005), *Cookbook Formulae for Audio EQ Biquad Filter Coefficients*;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Direct Form II Transposed minimizes internal state dynamic range; all cookbook constructors
/// produce poles strictly inside $|z| < 1$ for $0 < f_0 < f_s / 2$ and $Q > 0$.
///
/// # Domain of Validity
/// Requires finite $f_s > 0$, $0 < f_0 < f_s / 2$, and $Q > 0$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiquadFilter {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

#[verified_engine::verified]
fn validate_biquad_params(
    sample_rate: f64,
    freq: f64,
    q: f64,
) -> Result<(f64, f64, f64), DspError> {
    if !sample_rate.is_finite()
        || sample_rate <= 0.0
        || !freq.is_finite()
        || freq <= 0.0
        || freq >= 0.5 * sample_rate
        || !q.is_finite()
        || q <= 0.0
    {
        return Err(DspError::InvalidParameter {
            name: "biquad_params",
            value: freq,
        });
    }
    let w0 = 2.0 * PI * freq / sample_rate;
    let cos_w0 = w0.cos();
    let alpha = w0.sin() / (2.0 * q);
    Ok((cos_w0, alpha, w0.sin()))
}

impl BiquadFilter {
    /// Creates a biquad from unnormalized coefficients `(b0, b1, b2, a0, a1, a2)`.
    #[verified_engine::verified]
    pub fn from_coeffs(
        b0: f64,
        b1: f64,
        b2: f64,
        a0: f64,
        a1: f64,
        a2: f64,
    ) -> Result<Self, DspError> {
        if !a0.is_finite() || a0.abs() <= 1e-15 {
            return Err(DspError::InvalidParameter {
                name: "a0",
                value: a0,
            });
        }
        let inv = 1.0 / a0;
        debug_assert!(inv.is_finite());
        Ok(Self {
            b0: b0 * inv,
            b1: b1 * inv,
            b2: b2 * inv,
            a1: a1 * inv,
            a2: a2 * inv,
            z1: 0.0,
            z2: 0.0,
        })
    }

    /// Audio EQ Cookbook 2nd-order lowpass filter.
    #[verified_engine::verified]
    pub fn lowpass(sample_rate: f64, cutoff_hz: f64, q: f64) -> Result<Self, DspError> {
        let (c, alpha, _) = validate_biquad_params(sample_rate, cutoff_hz, q)?;
        debug_assert!(alpha > 0.0 && c.abs() <= 1.0);
        let b1 = 1.0 - c;
        Self::from_coeffs(0.5 * b1, b1, 0.5 * b1, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    /// Audio EQ Cookbook 2nd-order highpass filter.
    #[verified_engine::verified]
    pub fn highpass(sample_rate: f64, cutoff_hz: f64, q: f64) -> Result<Self, DspError> {
        let (c, alpha, _) = validate_biquad_params(sample_rate, cutoff_hz, q)?;
        debug_assert!(alpha > 0.0 && c.abs() <= 1.0);
        let b0 = 0.5 * (1.0 + c);
        Self::from_coeffs(b0, -(1.0 + c), b0, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    /// Audio EQ Cookbook constant-0 dB-peak-gain bandpass filter.
    #[verified_engine::verified]
    pub fn bandpass(sample_rate: f64, center_hz: f64, q: f64) -> Result<Self, DspError> {
        let (c, alpha, _) = validate_biquad_params(sample_rate, center_hz, q)?;
        debug_assert!(alpha > 0.0 && c.abs() <= 1.0);
        Self::from_coeffs(alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    /// Audio EQ Cookbook notch (band-reject) filter.
    #[verified_engine::verified]
    pub fn notch(sample_rate: f64, center_hz: f64, q: f64) -> Result<Self, DspError> {
        let (c, alpha, _) = validate_biquad_params(sample_rate, center_hz, q)?;
        debug_assert!(alpha > 0.0 && c.abs() <= 1.0);
        Self::from_coeffs(1.0, -2.0 * c, 1.0, 1.0 + alpha, -2.0 * c, 1.0 - alpha)
    }

    /// Audio EQ Cookbook peaking EQ filter with `gain_db` decibels at `center_hz`.
    #[verified_engine::verified]
    pub fn peaking_eq(
        sample_rate: f64,
        center_hz: f64,
        q: f64,
        gain_db: f64,
    ) -> Result<Self, DspError> {
        let (c, alpha, _) = validate_biquad_params(sample_rate, center_hz, q)?;
        let amp = 10.0_f64.powf(gain_db / 40.0);
        debug_assert!(amp > 0.0 && amp.is_finite());
        Self::from_coeffs(
            1.0 + alpha * amp,
            -2.0 * c,
            1.0 - alpha * amp,
            1.0 + alpha / amp,
            -2.0 * c,
            1.0 - alpha / amp,
        )
    }

    /// Audio EQ Cookbook low-shelf filter with `gain_db` decibels below `cutoff_hz`.
    #[verified_engine::verified]
    pub fn low_shelf(
        sample_rate: f64,
        cutoff_hz: f64,
        q: f64,
        gain_db: f64,
    ) -> Result<Self, DspError> {
        let (c, alpha, _) = validate_biquad_params(sample_rate, cutoff_hz, q)?;
        let amp = 10.0_f64.powf(gain_db / 40.0);
        debug_assert!(amp > 0.0 && amp.is_finite());
        let two_sqrt_a_alpha = 2.0 * amp.sqrt() * alpha;
        Self::from_coeffs(
            amp * ((amp + 1.0) - (amp - 1.0) * c + two_sqrt_a_alpha),
            2.0 * amp * ((amp - 1.0) - (amp + 1.0) * c),
            amp * ((amp + 1.0) - (amp - 1.0) * c - two_sqrt_a_alpha),
            (amp + 1.0) + (amp - 1.0) * c + two_sqrt_a_alpha,
            -2.0 * ((amp - 1.0) + (amp + 1.0) * c),
            (amp + 1.0) + (amp - 1.0) * c - two_sqrt_a_alpha,
        )
    }

    /// Audio EQ Cookbook high-shelf filter with `gain_db` decibels above `cutoff_hz`.
    #[verified_engine::verified]
    pub fn high_shelf(
        sample_rate: f64,
        cutoff_hz: f64,
        q: f64,
        gain_db: f64,
    ) -> Result<Self, DspError> {
        let (c, alpha, _) = validate_biquad_params(sample_rate, cutoff_hz, q)?;
        let amp = 10.0_f64.powf(gain_db / 40.0);
        let two_sqrt_a_alpha = 2.0 * amp.sqrt() * alpha;
        Self::from_coeffs(
            amp * ((amp + 1.0) + (amp - 1.0) * c + two_sqrt_a_alpha),
            -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * c),
            amp * ((amp + 1.0) + (amp - 1.0) * c - two_sqrt_a_alpha),
            (amp + 1.0) - (amp - 1.0) * c + two_sqrt_a_alpha,
            2.0 * ((amp - 1.0) - (amp + 1.0) * c),
            (amp + 1.0) - (amp - 1.0) * c - two_sqrt_a_alpha,
        )
    }

    /// Resets internal delay registers to zero.
    #[verified_engine::verified]
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// Filters a single sample in-place with **zero heap allocations**.
    #[inline]
    #[verified_engine::verified]
    pub fn process_sample(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    /// Filters `input` into `output` with **zero heap allocations**.
    #[verified_engine::verified]
    pub fn process_into(&mut self, input: &[f64], output: &mut [f64]) -> Result<(), DspError> {
        if input.len() != output.len() {
            return Err(DspError::BufferMismatch {
                expected: input.len(),
                actual: output.len(),
            });
        }
        for (dst, &x) in output.iter_mut().zip(input.iter()) {
            *dst = self.process_sample(x);
        }
        Ok(())
    }

    /// Evaluates the complex frequency response $H(e^{j 2\pi f / f_s})$.
    #[must_use]
    #[verified_engine::verified]
    pub fn frequency_response(&self, freq_hz: f64, sample_rate: f64) -> Complex64 {
        let w = 2.0 * PI * freq_hz / sample_rate;
        let z1 = Complex64::new(w.cos(), -w.sin());
        let z2 = z1 * z1;
        let num = Complex64::new(self.b0, 0.0) + z1 * self.b1 + z2 * self.b2;
        let den = Complex64::new(1.0, 0.0) + z1 * self.a1 + z2 * self.a2;
        num / den
    }
}

/// Cascaded Butterworth IIR lowpass filter of order $N \in [1, 8]$ implemented as second-order
/// [`BiquadFilter`] sections (zero heap allocation).
///
/// ## Mathematical Formulation
/// Places $N$ analog Butterworth poles at $s_k = \Omega_c e^{j\pi(2k + N + 1)/(2N)}$ with
/// pre-warped cutoff $\Omega_c = \tan(\pi f_c / f_s)$ and maps each conjugate pair via the
/// bilinear transform into a stable second-order section.
///
/// Reference: Oppenheim & Schafer (2009), *Discrete-Time Signal Processing*, Ch. 7;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Cascaded SOS factorization preserves pole radius $< 1$ up to order 8 without high-order
/// polynomial coefficient sensitivity.
///
/// # Domain of Validity
/// Requires `1 <= order <= 8`, `sample_rate > 0`, and `0 < cutoff_hz < sample_rate / 2`.
#[derive(Clone, Copy, Debug)]
pub struct ButterworthIir {
    sections: [BiquadFilter; 4],
    num_sections: usize,
}

impl ButterworthIir {
    /// Designs a maximally flat `order`-th order digital Butterworth lowpass filter (`1..=8`).
    #[verified_engine::verified]
    pub fn lowpass(order: usize, sample_rate: f64, cutoff_hz: f64) -> Result<Self, DspError> {
        if order == 0 || order > 8 {
            return Err(DspError::InvalidParameter {
                name: "order",
                value: order as f64,
            });
        }
        let _ = validate_biquad_params(sample_rate, cutoff_hz, core::f64::consts::FRAC_1_SQRT_2)?;
        let identity = BiquadFilter::from_coeffs(1.0, 0.0, 0.0, 1.0, 0.0, 0.0)?;
        let mut sections = [identity; 4];
        let mut idx = 0usize;
        let pairs = order / 2;
        for k in 0..pairs {
            let theta = PI * (2 * k + 1) as f64 / (2 * order) as f64;
            let q = 1.0 / (2.0 * theta.cos());
            sections[idx] = BiquadFilter::lowpass(sample_rate, cutoff_hz, q)?;
            idx += 1;
        }
        if order % 2 == 1 {
            let k = (PI * cutoff_hz / sample_rate).tan();
            let a0 = 1.0 + k;
            sections[idx] = BiquadFilter::from_coeffs(k, k, 0.0, a0, k - 1.0, 0.0)?;
            idx += 1;
        }
        Ok(Self {
            sections,
            num_sections: idx,
        })
    }

    /// Resets all biquad section delay states to zero.
    #[verified_engine::verified]
    pub fn reset(&mut self) {
        for s in &mut self.sections[..self.num_sections] {
            s.reset();
        }
    }

    /// Processes `input` through all cascaded SOS stages into `output` with **zero heap allocations**.
    #[verified_engine::verified]
    pub fn process_into(&mut self, input: &[f64], output: &mut [f64]) -> Result<(), DspError> {
        if input.len() != output.len() {
            return Err(DspError::BufferMismatch {
                expected: input.len(),
                actual: output.len(),
            });
        }
        for (dst, &x) in output.iter_mut().zip(input.iter()) {
            let mut v = x;
            for sec in &mut self.sections[..self.num_sections] {
                v = sec.process_sample(v);
            }
            *dst = v;
        }
        Ok(())
    }

    /// Evaluates the cascaded frequency response $H(e^{j 2\pi f / f_s})$.
    #[must_use]
    #[verified_engine::verified]
    pub fn frequency_response(&self, freq_hz: f64, sample_rate: f64) -> Complex64 {
        let mut h = Complex64::new(1.0, 0.0);
        for sec in &self.sections[..self.num_sections] {
            h *= sec.frequency_response(freq_hz, sample_rate);
        }
        h
    }
}
