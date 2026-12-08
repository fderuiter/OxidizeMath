// [cite:cs]
//! Arena-backed Short-Time Fourier Transform (`StftWorkspace`), Constant-Overlap-Add `ISTFT`,
//! and Mel-frequency cepstral coefficients (`MelFilterbank`).

use crate::error::DspError;
use core::f64::consts::PI;
use engine_spectral::{
    WindowKind, irfft_1d_workspace_bytes, stft_num_frames, stft_workspace_bytes, try_irfft_1d,
    try_stft, try_stft_power, window_weight,
};
use math_memory::{OwnedByteArena, SolverWorkspace};
use math_scalars::Complex64;

/// Reusable [`OwnedByteArena`]-backed workspace for zero-allocation `STFT`, power spectrograms,
/// and Constant-Overlap-Add (COLA) `ISTFT` synthesis.
///
/// ## Mathematical Formulation
/// Forward analysis computes $S_{m,k} = \sum_{n=0}^{W-1} x_{m H + n} w_n e^{-2\pi i k n / W}$;
/// overlap-add synthesis reconstructs
/// $$\hat{x}_t = \frac{\sum_m w_{t - m H}\,\operatorname{IRFFT}(S_m)_{t - m H}}{\sum_m w_{t - m H}^2}.$$
///
/// Reference: Griffin & Lim (1984), DOI: `10.1109/TASSP.1984.1164317`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Normalizes overlap-add samples by $\sum_m w_{t - m H}^2$ wherever the window energy exceeds
/// $10^{-12}$, yielding machine-precision reconstruction under periodic Hann/Hamming 50% overlap.
///
/// # Domain of Validity
/// Requires `window_len >= 2`, `1 <= hop_size <= window_len`, and preallocated arena capacity.
#[derive(Clone, Debug)]
pub struct StftWorkspace {
    window_len: usize,
    hop_size: usize,
    window: WindowKind,
    arena: OwnedByteArena,
}

impl StftWorkspace {
    /// Creates a preallocated [`StftWorkspace`] for frames of `window_len` and hop `hop_size`.
    pub fn new(window_len: usize, hop_size: usize, window: WindowKind) -> Result<Self, DspError> {
        if window_len < 2 || hop_size == 0 || hop_size > window_len {
            return Err(DspError::InvalidParameter {
                name: "stft_window_or_hop",
                value: window_len as f64,
            });
        }
        let fwd_bytes = stft_workspace_bytes::<f64>(window_len);
        let inv_bytes = irfft_1d_workspace_bytes::<f64>(window_len)
            .saturating_add(window_len * 3 * core::mem::size_of::<f64>())
            .saturating_add(128);
        let arena = OwnedByteArena::with_capacity(fwd_bytes.max(inv_bytes));
        Ok(Self {
            window_len,
            hop_size,
            window,
            arena,
        })
    }

    /// Returns the number of frequency bins `window_len / 2 + 1` per frame.
    #[must_use]
    #[verified_engine::verified]
    pub const fn num_bins(&self) -> usize {
        self.window_len / 2 + 1
    }

    /// Returns the number of complete STFT frames for a signal of length `signal_len`.
    #[verified_engine::verified]
    pub fn num_frames(&self, signal_len: usize) -> Result<usize, DspError> {
        Ok(stft_num_frames(signal_len, self.window_len, self.hop_size)?)
    }

    /// Computes the complex Hermitian STFT of `signal` into `frames_out` with **zero heap allocations**.
    #[verified_engine::verified]
    pub fn stft_into(
        &mut self,
        signal: &[f64],
        frames_out: &mut [Complex64],
    ) -> Result<usize, DspError> {
        self.arena.reset();
        let n = try_stft(
            signal,
            self.window_len,
            self.hop_size,
            self.window,
            frames_out,
            &mut self.arena,
        )?;
        debug_assert!(n * self.num_bins() <= frames_out.len());
        Ok(n)
    }

    /// Computes the power spectrogram $|S_{m,k}|^2$ into `power_out` with **zero heap allocations**.
    #[verified_engine::verified]
    pub fn power_spectrogram_into(
        &mut self,
        signal: &[f64],
        power_out: &mut [f64],
    ) -> Result<usize, DspError> {
        self.arena.reset();
        let n = try_stft_power(
            signal,
            self.window_len,
            self.hop_size,
            self.window,
            power_out,
            &mut self.arena,
        )?;
        debug_assert!(n * self.num_bins() <= power_out.len());
        Ok(n)
    }

    /// Reconstructs a time-domain signal from `frames` (`num_frames * num_bins()`) into `signal_out`
    /// (`>= (num_frames - 1) * hop_size + window_len`) via overlap-add synthesis with **zero heap allocations**.
    #[verified_engine::verified]
    pub fn istft_into(
        &mut self,
        frames: &[Complex64],
        num_frames: usize,
        signal_out: &mut [f64],
        norm_scratch: &mut [f64],
    ) -> Result<usize, DspError> {
        let bins = self.num_bins();
        if num_frames == 0 || frames.len() != num_frames * bins {
            return Err(DspError::BufferMismatch {
                expected: num_frames * bins,
                actual: frames.len(),
            });
        }
        let out_len = (num_frames - 1) * self.hop_size + self.window_len;
        if signal_out.len() < out_len || norm_scratch.len() < out_len {
            return Err(DspError::BufferMismatch {
                expected: out_len,
                actual: signal_out.len().min(norm_scratch.len()),
            });
        }
        signal_out[..out_len].fill(0.0);
        norm_scratch[..out_len].fill(0.0);
        self.arena.reset();
        let mut cur = self.arena.cursor();
        let weights = cur.alloc_slice::<f64>(self.window_len)?;
        let time_frame = cur.alloc_slice::<f64>(self.window_len)?;
        let mut sub_ws = cur.into_arena();
        for (i, w) in weights.iter_mut().enumerate() {
            *w = window_weight(self.window, i, self.window_len);
        }
        for m in 0..num_frames {
            let spec = &frames[m * bins..(m + 1) * bins];
            try_irfft_1d(spec, time_frame, &mut sub_ws)?;
            let base = m * self.hop_size;
            for i in 0..self.window_len {
                let w = weights[i];
                signal_out[base + i] += time_frame[i] * w;
                norm_scratch[base + i] += w * w;
            }
        }
        for i in 0..out_len {
            if norm_scratch[i] > 1e-12 {
                signal_out[i] /= norm_scratch[i];
            }
        }
        Ok(out_len)
    }
}

#[inline]
#[verified_engine::verified]
fn hz_to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

#[inline]
#[verified_engine::verified]
fn mel_to_hz(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

/// Triangular Mel filterbank and DCT-II Mel-Frequency Cepstral Coefficient (`MFCC`) extractor.
///
/// ## Mathematical Formulation
/// Projects power spectrum bins onto $M$ overlapping triangular filters uniformly spaced on the
/// Mel scale $m(f) = 2595 \log_{10}(1 + f / 700)$, applies $\ln(\max(E_m, 10^{-12}))$, and
/// computes $c_k = \sum_{m=0}^{M-1} \ln(E_m)\cos\bigl(\frac{\pi k (m + 0.5)}{M}\bigr)$.
///
/// Reference: Davis & Mermelstein (1980), DOI: `10.1109/TASSP.1980.1163420`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Floors filterbank energies at $10^{-12}$ before taking logarithms to prevent $-\infty$ on silence.
///
/// # Domain of Validity
/// Requires `sample_rate > 0`, `fft_len >= 4`, `0 <= f_min < f_max <= sample_rate / 2`, and `num_mels >= 1`.
#[derive(Clone, Debug)]
pub struct MelFilterbank {
    fft_len: usize,
    num_mels: usize,
    weights: Vec<f64>,
}

impl MelFilterbank {
    /// Precomputes the `num_mels x (fft_len / 2 + 1)` triangular Mel filterbank matrix.
    pub fn new(
        sample_rate: f64,
        fft_len: usize,
        num_mels: usize,
        f_min: f64,
        f_max: f64,
    ) -> Result<Self, DspError> {
        if !sample_rate.is_finite()
            || sample_rate <= 0.0
            || fft_len < 4
            || num_mels == 0
            || f_min < 0.0
            || f_max <= f_min
            || f_max > 0.5 * sample_rate + 1e-9
        {
            return Err(DspError::InvalidParameter {
                name: "mel_filterbank_config",
                value: sample_rate,
            });
        }
        let bins = fft_len / 2 + 1;
        let mel_min = hz_to_mel(f_min);
        let mel_max = hz_to_mel(f_max);
        let mut center_bins = vec![0.0_f64; num_mels + 2];
        for (i, slot) in center_bins.iter_mut().enumerate() {
            let mel = mel_min + (mel_max - mel_min) * (i as f64) / ((num_mels + 1) as f64);
            let hz = mel_to_hz(mel);
            *slot = hz * (fft_len as f64) / sample_rate;
        }
        let mut weights = vec![0.0_f64; num_mels * bins];
        for (m, row) in weights.chunks_exact_mut(bins).enumerate() {
            let left = center_bins[m];
            let center = center_bins[m + 1];
            let right = center_bins[m + 2];
            for (k, slot) in row.iter_mut().enumerate() {
                let kf = k as f64;
                *slot = if kf >= left && kf <= center && center > left {
                    (kf - left) / (center - left)
                } else if kf > center && kf <= right && right > center {
                    (right - kf) / (right - center)
                } else {
                    0.0
                };
            }
        }
        Ok(Self {
            fft_len,
            num_mels,
            weights,
        })
    }

    /// Extracts `mfcc_out.len()` Mel-frequency cepstral coefficients from one `power_frame`
    /// (`len == fft_len / 2 + 1`) using `log_mel_scratch` (`len >= num_mels`) with **zero heap allocations**.
    #[verified_engine::verified]
    pub fn mfcc_into(
        &self,
        power_frame: &[f64],
        log_mel_scratch: &mut [f64],
        mfcc_out: &mut [f64],
    ) -> Result<(), DspError> {
        let bins = self.fft_len / 2 + 1;
        if power_frame.len() != bins || log_mel_scratch.len() < self.num_mels {
            return Err(DspError::BufferMismatch {
                expected: bins,
                actual: power_frame.len(),
            });
        }
        for (m, log_mel) in log_mel_scratch.iter_mut().enumerate().take(self.num_mels) {
            let row = &self.weights[m * bins..(m + 1) * bins];
            let mut energy = 0.0;
            for (&w, &p) in row.iter().zip(power_frame.iter()) {
                energy += w * p;
            }
            *log_mel = energy.max(1e-12).ln();
        }
        let m_f = self.num_mels as f64;
        for (c, dst) in mfcc_out.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (m, &log_mel) in log_mel_scratch.iter().enumerate().take(self.num_mels) {
                sum += log_mel * (PI * (c as f64) * (m as f64 + 0.5) / m_f).cos();
            }
            *dst = sum;
        }
        Ok(())
    }
}
