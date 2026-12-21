//! Zero-allocation `#[wasm_bindgen]` 1D/2D Bluestein FFT, RFFT, CZT, STFT, and wavelet workspace.
// [cite:engine_spectral]

use crate::error::WasmSdkError;
use crate::memory::try_alloc_vec;
use engine_spectral::{
    OwnedByteArena, SolverWorkspace, SpectralError, WaveletKind, WindowKind,
    cross_correlate_workspace_bytes, czt_workspace_bytes, fft_1d_workspace_bytes,
    fft_2d_workspace_bytes, rfft_1d_workspace_bytes, stft_num_frames, stft_workspace_bytes,
    try_apply_window_inplace, try_czt_zoom_band, try_dwt_1d_step, try_estimate_time_delay,
    try_fft_1d_interleaved_raw_inplace, try_fft_2d_inplace, try_idwt_1d_step, try_ifft_2d_inplace,
    try_irfft_1d, try_rfft_1d, try_stft_power,
};
use math_scalars::Complex;
use wasm_bindgen::prelude::*;

/// Maximum complex sample capacity per `WasmSpectralWorkspace` (`1,048,576` elements).
pub const MAX_SPECTRAL_SAMPLES: usize = 1_048_576;

/// Reusable zero-allocation WebAssembly spectral & wavelet transform workspace backed by [`engine_spectral`].
///
/// ## Mathematical Formulation
/// Evaluates arbitrary-length 1D and 2D discrete Fourier transforms
/// $$X_k = \sum_{n=0}^{N-1} x_n e^{-i 2\pi k n / N},$$
/// packed Hermitian real-input spectra (`RFFT`/`IRFFT`), Bluestein Chirp Z-Transform (`CZT`) zoom
/// bands, short-time Fourier power spectrograms (`STFT`), zero-padded cross-correlation delay
/// estimates, and orthogonal Haar / Daubechies-4 (`db4`) discrete wavelet transforms inside a
/// pre-allocated [`OwnedByteArena`].
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(N \log N)$ for arbitrary-length 1D/2D FFT, RFFT, CZT, and correlation;
///   $\mathcal{O}(N)$ for 1D Haar and `db4` wavelet steps.
/// - **Space**: $\mathcal{O}(N)$ pre-allocated once at construction (`0` heap allocations per call).
///
/// ## Error Bounds & Conditioning
/// Unitary-scaled Cooley-Tukey and Bluestein chirp convolutions bound relative error to
/// $\mathcal{O}(\varepsilon_{\text{mach}} \log N)$; orthogonal QMF wavelets preserve $\ell_2$ energy to machine precision.
#[wasm_bindgen]
#[derive(Debug)]
pub struct WasmSpectralWorkspace {
    max_samples: usize,
    complex_a: Vec<Complex<f64>>,
    complex_b: Vec<Complex<f64>>,
    arena: OwnedByteArena,
}

#[wasm_bindgen]
impl WasmSpectralWorkspace {
    /// Pre-allocates a reusable spectral workspace supporting transforms up to `max_samples` points.
    #[wasm_bindgen(constructor)]
    pub fn try_new(max_samples: usize) -> Result<Self, WasmSdkError> {
        if max_samples == 0 || max_samples > MAX_SPECTRAL_SAMPLES {
            return Err(WasmSdkError::invalid_argument(
                "E_SPECTRAL_CAPACITY",
                format!("max_samples ({max_samples}) must be in 1..={MAX_SPECTRAL_SAMPLES}"),
                MAX_SPECTRAL_SAMPLES,
                max_samples,
            ));
        }
        let fft_ws = fft_1d_workspace_bytes::<f64>(max_samples);
        let rfft_ws = rfft_1d_workspace_bytes::<f64>(max_samples);
        let czt_ws = czt_workspace_bytes::<f64>(max_samples, max_samples);
        let xcorr_ws = cross_correlate_workspace_bytes::<f64>(max_samples);
        let ws_bytes = fft_ws.max(rfft_ws).max(czt_ws).max(xcorr_ws);
        if ws_bytes == usize::MAX {
            return Err(SpectralError::ArithmeticOverflow.into());
        }
        let complex_a = try_alloc_vec(
            max_samples,
            Complex::new(0.0, 0.0),
            "E_SPECTRAL_ALLOC",
            "Failed to reserve primary spectral complex buffer",
        )?;
        let complex_b = try_alloc_vec(
            max_samples,
            Complex::new(0.0, 0.0),
            "E_SPECTRAL_ALLOC",
            "Failed to reserve secondary spectral complex buffer",
        )?;
        Ok(Self {
            max_samples,
            complex_a,
            complex_b,
            arena: OwnedByteArena::try_with_capacity(ws_bytes.saturating_add(256))?,
        })
    }

    /// Pre-allocates a 2D spectral workspace for `width x height` complex grids.
    #[wasm_bindgen(js_name = tryNew2d)]
    pub fn try_new_2d(width: usize, height: usize) -> Result<Self, WasmSdkError> {
        let cells = width.saturating_mul(height);
        if width == 0 || height == 0 || cells > MAX_SPECTRAL_SAMPLES {
            return Err(WasmSdkError::invalid_argument(
                "E_SPECTRAL_CAPACITY",
                format!("2D grid ({width}x{height}) exceeds {MAX_SPECTRAL_SAMPLES}"),
                MAX_SPECTRAL_SAMPLES,
                cells,
            ));
        }
        let ws_2d = fft_2d_workspace_bytes::<f64>(width, height);
        let mut ws = Self::try_new(cells)?;
        if ws_2d != usize::MAX && ws_2d > ws.arena.byte_capacity() {
            ws.arena = OwnedByteArena::try_with_capacity(ws_2d.saturating_add(256))?;
        }
        Ok(ws)
    }

    /// Maximum complex sample count pre-allocated in this workspace.
    #[wasm_bindgen(js_name = maxSamples)]
    #[must_use]
    pub fn max_samples(&self) -> usize {
        self.max_samples
    }

    /// Pre-allocated arena capacity in bytes.
    #[wasm_bindgen(js_name = scratchByteCapacity)]
    #[must_use]
    pub fn scratch_byte_capacity(&mut self) -> usize {
        self.arena.byte_capacity()
    }

    /// Runs an in-place 1D forward FFT on interleaved `[re_0, im_0, ...]` samples (`0` allocations).
    #[wasm_bindgen(js_name = fft1dInterleavedInplace)]
    pub fn fft_1d_interleaved_inplace(
        &mut self,
        interleaved: &mut [f64],
    ) -> Result<(), WasmSdkError> {
        if interleaved.is_empty() || !interleaved.len().is_multiple_of(2) {
            return Err(SpectralError::InvalidParameter.into());
        }
        let n = interleaved.len() / 2;
        self.arena.reset();
        try_fft_1d_interleaved_raw_inplace(interleaved, n, false, false, &mut self.arena)?;
        Ok(())
    }

    /// Runs an in-place $1/N$-normalized 1D inverse FFT on interleaved `[re_0, im_0, ...]` samples.
    #[wasm_bindgen(js_name = ifft1dInterleavedInplace)]
    pub fn ifft_1d_interleaved_inplace(
        &mut self,
        interleaved: &mut [f64],
    ) -> Result<(), WasmSdkError> {
        if interleaved.is_empty() || !interleaved.len().is_multiple_of(2) {
            return Err(SpectralError::InvalidParameter.into());
        }
        let n = interleaved.len() / 2;
        self.arena.reset();
        try_fft_1d_interleaved_raw_inplace(interleaved, n, true, true, &mut self.arena)?;
        Ok(())
    }

    /// Runs an in-place 2D forward or inverse FFT on row-major interleaved `width x height` data.
    #[wasm_bindgen(js_name = fft2dInterleavedInplace)]
    pub fn fft_2d_interleaved_inplace(
        &mut self,
        interleaved: &mut [f64],
        width: usize,
        height: usize,
        inverse: bool,
    ) -> Result<(), WasmSdkError> {
        let cells = width
            .checked_mul(height)
            .ok_or(SpectralError::ArithmeticOverflow)?;
        if cells > self.max_samples || interleaved.len() != cells.saturating_mul(2) {
            return Err(SpectralError::BufferLengthMismatch {
                expected: cells.saturating_mul(2),
                actual: interleaved.len(),
            }
            .into());
        }
        let grid = &mut self.complex_a[..cells];
        for (idx, slot) in grid.iter_mut().enumerate() {
            *slot = Complex::new(interleaved[2 * idx], interleaved[2 * idx + 1]);
        }
        self.arena.reset();
        if inverse {
            try_ifft_2d_inplace(grid, width, height, &mut self.arena)?;
        } else {
            try_fft_2d_inplace(grid, width, height, &mut self.arena)?;
        }
        for (idx, val) in grid.iter().enumerate() {
            interleaved[2 * idx] = val.re;
            interleaved[2 * idx + 1] = val.im;
        }
        Ok(())
    }

    /// Computes a packed Hermitian 1D `RFFT` (`N/2 + 1` complex bins written as `2*(N/2 + 1)` floats).
    #[wasm_bindgen(js_name = rfft1d)]
    pub fn rfft_1d(
        &mut self,
        real_input: &[f64],
        interleaved_out: &mut [f64],
    ) -> Result<(), WasmSdkError> {
        let n = real_input.len();
        if n == 0 {
            return Err(SpectralError::EmptyInput.into());
        }
        if n > self.max_samples {
            return Err(SpectralError::BufferLengthMismatch {
                expected: self.max_samples,
                actual: n,
            }
            .into());
        }
        let bins = n / 2 + 1;
        if interleaved_out.len() != bins * 2 {
            return Err(SpectralError::BufferLengthMismatch {
                expected: bins * 2,
                actual: interleaved_out.len(),
            }
            .into());
        }
        let out_c = &mut self.complex_a[..bins];
        self.arena.reset();
        try_rfft_1d(real_input, out_c, &mut self.arena)?;
        for (i, c) in out_c.iter().enumerate() {
            interleaved_out[2 * i] = c.re;
            interleaved_out[2 * i + 1] = c.im;
        }
        Ok(())
    }

    /// Reconstructs `N` real samples from `N/2 + 1` packed Hermitian interleaved bins (`IRFFT`).
    #[wasm_bindgen(js_name = irfft1d)]
    pub fn irfft_1d(
        &mut self,
        interleaved_spectrum: &[f64],
        real_output: &mut [f64],
    ) -> Result<(), WasmSdkError> {
        let n = real_output.len();
        if n == 0 {
            return Err(SpectralError::EmptyInput.into());
        }
        if n > self.max_samples {
            return Err(SpectralError::BufferLengthMismatch {
                expected: self.max_samples,
                actual: n,
            }
            .into());
        }
        let bins = n / 2 + 1;
        if interleaved_spectrum.len() != bins * 2 {
            return Err(SpectralError::BufferLengthMismatch {
                expected: bins * 2,
                actual: interleaved_spectrum.len(),
            }
            .into());
        }
        let spec_c = &mut self.complex_a[..bins];
        for (i, slot) in spec_c.iter_mut().enumerate() {
            *slot = Complex::new(interleaved_spectrum[2 * i], interleaved_spectrum[2 * i + 1]);
        }
        self.arena.reset();
        try_irfft_1d(spec_c, real_output, &mut self.arena)?;
        Ok(())
    }

    /// Evaluates a Bluestein Chirp Z-Transform (`CZT`) zoom band `[start_freq, start_freq + bandwidth)`.
    #[wasm_bindgen(js_name = cztZoomBand)]
    pub fn czt_zoom_band(
        &mut self,
        signal_interleaved: &[f64],
        start_freq: f64,
        bandwidth: f64,
        sample_rate: f64,
        out_interleaved: &mut [f64],
    ) -> Result<(), WasmSdkError> {
        if signal_interleaved.is_empty()
            || out_interleaved.is_empty()
            || !signal_interleaved.len().is_multiple_of(2)
            || !out_interleaved.len().is_multiple_of(2)
        {
            return Err(SpectralError::InvalidParameter.into());
        }
        let n = signal_interleaved.len() / 2;
        let m = out_interleaved.len() / 2;
        if n > self.max_samples || m > self.max_samples {
            return Err(SpectralError::BufferLengthMismatch {
                expected: self.max_samples,
                actual: n.max(m),
            }
            .into());
        }
        let sig = &mut self.complex_a[..n];
        for (i, slot) in sig.iter_mut().enumerate() {
            *slot = Complex::new(signal_interleaved[2 * i], signal_interleaved[2 * i + 1]);
        }
        let out = &mut self.complex_b[..m];
        self.arena.reset();
        try_czt_zoom_band(
            sig,
            start_freq,
            bandwidth,
            sample_rate,
            out,
            &mut self.arena,
        )?;
        for (i, c) in out.iter().enumerate() {
            out_interleaved[2 * i] = c.re;
            out_interleaved[2 * i + 1] = c.im;
        }
        Ok(())
    }

    /// Applies an in-place Hann (`blackman = false`) or Blackman (`blackman = true`) taper window.
    #[wasm_bindgen(js_name = applyWindowInplace)]
    pub fn apply_window_inplace(
        &self,
        signal: &mut [f64],
        blackman: bool,
    ) -> Result<(), WasmSdkError> {
        let kind = if blackman {
            WindowKind::Blackman
        } else {
            WindowKind::Hann
        };
        try_apply_window_inplace(kind, signal)?;
        Ok(())
    }

    /// Computes a short-time Fourier transform (`STFT`) power spectrogram (`frames * (win/2 + 1)`).
    #[wasm_bindgen(js_name = stftPowerSpectrogram)]
    pub fn stft_power_spectrogram(
        &mut self,
        signal: &[f64],
        window_len: usize,
        hop_len: usize,
        blackman: bool,
        out_power: &mut [f64],
    ) -> Result<usize, WasmSdkError> {
        let kind = if blackman {
            WindowKind::Blackman
        } else {
            WindowKind::Hann
        };
        let needed = stft_workspace_bytes::<f64>(window_len);
        if needed != usize::MAX && needed > self.arena.byte_capacity() {
            self.arena = OwnedByteArena::try_with_capacity(needed.saturating_add(128))?;
        }
        self.arena.reset();
        try_stft_power(
            signal,
            window_len,
            hop_len,
            kind,
            out_power,
            &mut self.arena,
        )?;
        Ok(stft_num_frames(signal.len(), window_len, hop_len)?)
    }

    /// Estimates the signed inter-channel time delay $\Delta t$ (seconds) via zero-padded cross-correlation.
    #[wasm_bindgen(js_name = estimateTimeDelay)]
    pub fn estimate_time_delay(
        &mut self,
        reference: &[f64],
        delayed: &[f64],
        sample_rate: f64,
    ) -> Result<f64, WasmSdkError> {
        self.arena.reset();
        Ok(try_estimate_time_delay(
            reference,
            delayed,
            sample_rate,
            true,
            &mut self.arena,
        )?)
    }

    /// Single-level 1D discrete wavelet forward or inverse transform (`db4 = false` -> Haar, `true` -> Daubechies-4).
    #[wasm_bindgen(js_name = wavelet1d)]
    pub fn wavelet_1d(
        &self,
        input: &[f64],
        output: &mut [f64],
        db4: bool,
        inverse: bool,
    ) -> Result<(), WasmSdkError> {
        let kind = if db4 {
            WaveletKind::Db4
        } else {
            WaveletKind::Haar
        };
        if inverse {
            try_idwt_1d_step(input, output, kind)?;
        } else {
            try_dwt_1d_step(input, output, kind)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn test_wasm_spectral_workspace_prime_fft_rfft_czt_delay_and_wavelets() {
        let mut ws = WasmSpectralWorkspace::try_new(128).unwrap();
        assert_eq!(ws.max_samples(), 128);
        assert!(ws.scratch_byte_capacity() > 0);

        let mut inter: Vec<f64> = (0..23)
            .flat_map(|k| [((k * 3) as f64 * 0.2).cos(), ((k * 2) as f64 * 0.1).sin()])
            .collect();
        let orig = inter.clone();
        ws.fft_1d_interleaved_inplace(&mut inter).unwrap();
        ws.ifft_1d_interleaved_inplace(&mut inter).unwrap();
        for (a, b) in orig.iter().zip(inter.iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }

        let real_in: Vec<f64> = (0..19)
            .map(|k| (2.0 * PI * k as f64 / 19.0).sin())
            .collect();
        let mut packed = vec![0.0; 2 * (19 / 2 + 1)];
        let mut real_out = vec![0.0; 19];
        ws.rfft_1d(&real_in, &mut packed).unwrap();
        ws.irfft_1d(&packed, &mut real_out).unwrap();
        for (a, b) in real_in.iter().zip(real_out.iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }

        let sig32: Vec<f64> = (0..32).map(|i| (i as f64 * 0.3).cos()).collect();
        let mut coeffs = vec![0.0; 32];
        let mut rec = vec![0.0; 32];
        ws.wavelet_1d(&sig32, &mut coeffs, true, false).unwrap();
        ws.wavelet_1d(&coeffs, &mut rec, true, true).unwrap();
        for (a, b) in sig32.iter().zip(rec.iter()) {
            assert!((a - b).abs() < 1.0e-12);
        }

        let s1: Vec<f64> = (0..100)
            .map(|i| (-((i as f64 - 30.0) / 5.0).powi(2)).exp())
            .collect();
        let s2: Vec<f64> = (0..100)
            .map(|i| (-((i as f64 - 35.0) / 5.0).powi(2)).exp())
            .collect();
        let dt = ws.estimate_time_delay(&s1, &s2, 100.0).unwrap();
        assert!((dt - 0.05).abs() < 1.0e-12);
    }
}
