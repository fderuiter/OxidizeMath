// [cite:engine_spectral]
//! Zero-post-init-allocation 2D Discrete Fourier Transform analyzer built on [`crate::try_fft_2d_inplace`]
//! and pre-allocated [`OwnedByteArena`] scratch storage.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::analyzer2d_helpers::{
    build_hann_weights, compute_finite_mean, ensure_eq_math, ensure_math, insert_ranked_mode,
    insert_sorted_peak, is_canonical_half_plane,
};
use crate::fft2d::{fft_2d_workspace_bytes, try_fft_2d_inplace};
use crate::shift::{fftshift_index, ifftshift_index};
use math_commons::math_kernel::types::flatten_2d_index;
use math_memory::{OwnedByteArena, SolverWorkspace};
use math_scalars::{Complex, ComplexField, RealField};

/// Dominant non-DC spatial-frequency peak in a centered 2D magnitude spectrum.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpectralPeak2D {
    /// Signed horizontal wavenumber index $k_x \in [-W/2, W/2)$.
    pub kx: isize,
    /// Signed vertical wavenumber index $k_y \in [-H/2, H/2)$.
    pub ky: isize,
    /// Radial wavenumber magnitude $\sqrt{k_x^2 + k_y^2}$.
    pub k_radial: f64,
    /// Normalized spectral magnitude $|F(k_x, k_y)| / (W \cdot H)$.
    pub magnitude: f64,
}

/// Ranked non-DC 2D spatial Fourier mode with complex phase from a centered spectrum.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpectralMode2D {
    /// Signed horizontal wavenumber index $k_x \in [-W/2, W/2)$.
    pub kx: isize,
    /// Signed vertical wavenumber index $k_y \in [-H/2, H/2)$.
    pub ky: isize,
    /// Radial wavenumber magnitude $\sqrt{k_x^2 + k_y^2}$.
    pub k_radial: f64,
    /// Normalized spectral magnitude $|F(k_x, k_y)| / (W \cdot H)$.
    pub magnitude: f64,
    /// Principal complex Fourier phase $\operatorname{atan2}(\Im F, \Re F) \in [-\pi, \pi]$.
    pub phase: f64,
}

/// Pre-allocated 2D FFT spectral analyzer executing [`Self::compute_spectrum`] with zero dynamic
/// heap allocations over arbitrary even and odd grid sizes.
///
/// ## Mathematical Formulation
/// Subtracts the finite spatial mean $\bar{u}$, applies optional separable 2D Hann apodization
/// $w_x(x)\,w_y(y)$, evaluates $F(k_x, k_y) = \mathcal{F}_{2\text{D}}\{(u - \bar{u}) w\}$, and maps
/// normalized magnitudes $|F(k_x, k_y)| / (W H)$ onto zero-centered `fftshift` coordinates.
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(W H (\log W + \log H))$ per [`Self::compute_spectrum`] pass.
/// - **Space**: $\mathcal{O}(W H)$ pre-allocated at construction; `0` bytes allocated per pass.
///
/// ## Error Bounds & Conditioning
/// Separable Hann tapering suppresses non-periodic boundary leakage ($-31.5\text{ dB}$ first sidelobe),
/// while [`fftshift_index`] and [`ifftshift_index`] preserve DC alignment on both even and odd grids.
///
/// # Examples
/// ```rust
/// use engine_spectral::{SpectralAnalyzer2D, SpectralPeak2D};
///
/// let n = 16_usize;
/// let mut field = [0.0_f64; 256];
/// for y in 0..n {
///     for x in 0..n {
///         field[y * n + x] = (core::f64::consts::TAU * 3.0 * (x as f64) / (n as f64)).cos();
///     }
/// }
/// let mut analyzer = SpectralAnalyzer2D::new(n, n);
/// analyzer.set_hann_window(false);
/// analyzer.compute_spectrum(&field);
/// assert_eq!(analyzer.dominant_peak().kx.abs(), 3);
/// ```
#[derive(Clone)]
pub struct SpectralAnalyzer2D {
    width: usize,
    height: usize,
    spatial_complex: Vec<Complex<f64>>,
    arena: OwnedByteArena,
    hann_x: Vec<f64>,
    hann_y: Vec<f64>,
    magnitude_spectrum: Vec<f64>,
    use_hann_window: bool,
    dc_exclusion_radius_sq: isize,
}

impl fmt::Debug for SpectralAnalyzer2D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SpectralAnalyzer2D")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("use_hann_window", &self.use_hann_window)
            .field("dc_exclusion_radius_sq", &self.dc_exclusion_radius_sq)
            .finish()
    }
}

impl SpectralAnalyzer2D {
    /// Fallible companion to [`new`](Self::new).
    pub fn try_new(width: usize, height: usize) -> Result<Self, math_commons::error::MathError> {
        ensure_math(
            width >= 2 && height >= 2,
            "new: precondition or invariant violated",
        )?;
        let len =
            width
                .checked_mul(height)
                .ok_or(math_commons::error::MathError::NumericalError {
                    reason: "new: grid dimension overflow",
                })?;
        let hann_x = build_hann_weights(width);
        let hann_y = build_hann_weights(height);
        debug_assert_eq!(hann_x.len(), width);
        debug_assert_eq!(hann_y.len(), height);
        let ws_bytes = fft_2d_workspace_bytes::<f64>(width, height).max(64);
        let arena = OwnedByteArena::try_with_capacity(ws_bytes)?;
        Ok(Self {
            width,
            height,
            spatial_complex: vec![Complex::new(0.0, 0.0); len],
            arena,
            hann_x,
            hann_y,
            magnitude_spectrum: vec![0.0; len],
            use_hann_window: true,
            dc_exclusion_radius_sq: 0,
        })
    }

    /// Pre-allocates 2D complex work buffers, Hann weights, and [`OwnedByteArena`] scratch storage.
    pub fn new(width: usize, height: usize) -> Self {
        Self::try_new(width, height).expect("new preconditions must hold")
    }

    /// Configures whether separable 2D Hann windowing is applied prior to the forward FFT.
    #[verified_engine::verified]
    pub fn set_hann_window(&mut self, enabled: bool) {
        self.use_hann_window = enabled;
    }

    /// Configures the squared wavenumber radius $k_x^2 + k_y^2 \le r^2$ excluded around DC during
    /// peak and mode extraction (defaults to `0`, excluding only the DC bin `(0, 0)`).
    #[verified_engine::verified]
    pub fn set_dc_exclusion_radius_sq(&mut self, radius_sq: isize) {
        self.dc_exclusion_radius_sq = radius_sq.max(0);
    }

    /// Spectrum width $W$.
    #[verified_engine::verified]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Spectrum height $H$.
    #[verified_engine::verified]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Centered (`fftshift`) normalized 2D magnitude spectrum from the latest pass.
    #[verified_engine::verified]
    pub fn spectrum(&self) -> &[f64] {
        &self.magnitude_spectrum
    }

    /// Fallible companion to [`compute_spectrum`](Self::compute_spectrum).
    #[verified_engine::verified]
    pub fn try_compute_spectrum(
        &mut self,
        field: &[f64],
    ) -> Result<&[f64], math_commons::error::MathError> {
        let w = self.width;
        let h = self.height;
        ensure_eq_math(
            &(field.len()),
            &(w * h),
            "compute_spectrum: equality invariant violated",
        )?;
        self.load_windowed_input(field);
        self.arena.reset();
        try_fft_2d_inplace(&mut self.spatial_complex, w, h, &mut self.arena)
            .map_err(|e| e.into_math_error())?;
        self.write_shifted_magnitudes();
        debug_assert_eq!(self.magnitude_spectrum.len(), w * h);
        Ok(&self.magnitude_spectrum)
    }

    /// Computes the `fftshift`-centered 2D magnitude spectrum of `field` with zero heap allocations.
    #[verified_engine::verified]
    pub fn compute_spectrum(&mut self, field: &[f64]) -> &[f64] {
        self.try_compute_spectrum(field)
            .expect("compute_spectrum preconditions must hold")
    }

    #[verified_engine::verified]
    fn load_windowed_input(&mut self, field: &[f64]) {
        let w = self.width;
        let h = self.height;
        let mean = compute_finite_mean(field);
        for y in 0..h {
            let wy = if self.use_hann_window {
                self.hann_y[y]
            } else {
                1.0
            };
            for x in 0..w {
                let idx = flatten_2d_index(x, y, w);
                let wx = if self.use_hann_window {
                    self.hann_x[x]
                } else {
                    1.0
                };
                let val = if field[idx].is_finite() {
                    (field[idx] - mean) * wx * wy
                } else {
                    0.0
                };
                self.spatial_complex[idx] = Complex::new(val, 0.0);
            }
        }
        debug_assert_eq!(self.spatial_complex.len(), w * h);
    }

    #[verified_engine::verified]
    fn write_shifted_magnitudes(&mut self) {
        let w = self.width;
        let h = self.height;
        debug_assert!(w >= 2 && h >= 2);
        let inv_norm = 1.0 / ((w * h) as f64);
        for y in 0..h {
            let sy = fftshift_index(y, h);
            for x in 0..w {
                let sx = fftshift_index(x, w);
                let src_idx = flatten_2d_index(x, y, w);
                let dst_idx = flatten_2d_index(sx, sy, w);
                self.magnitude_spectrum[dst_idx] =
                    self.spatial_complex[src_idx].modulus() * inv_norm;
            }
        }
    }

    /// Identifies the strongest non-DC peak in the centered 2D magnitude spectrum.
    #[verified_engine::verified]
    pub fn dominant_peak(&self) -> SpectralPeak2D {
        let mut top = [SpectralPeak2D::default(); 1];
        let _ = self.top_peaks(&mut top);
        top[0]
    }

    /// Populates `out` with up to `out.len()` strongest distinct non-DC local maxima in the
    /// canonical Hermitian half-plane (including even-grid Nyquist bins) in descending `magnitude`
    /// order with zero heap allocations, returning the active count.
    #[verified_engine::verified]
    pub fn top_peaks(&self, out: &mut [SpectralPeak2D]) -> usize {
        out.fill(SpectralPeak2D::default());
        if out.is_empty() {
            return 0;
        }
        let (w, h) = (self.width, self.height);
        let (cx, cy) = ((w / 2) as isize, (h / 2) as isize);
        let mut count = 0_usize;
        for y in 0..h {
            let ky = (y as isize) - cy;
            for x in 0..w {
                let kx = (x as isize) - cx;
                if kx * kx + ky * ky <= self.dc_exclusion_radius_sq
                    || !is_canonical_half_plane(x, y, w, h, kx, ky)
                {
                    continue;
                }
                let mag = self.magnitude_spectrum[flatten_2d_index(x, y, w)];
                if mag <= 0.0 || !self.is_non_dc_local_max(x, y, mag) {
                    continue;
                }
                let k_rad = <f64 as ComplexField>::sqrt((kx * kx + ky * ky) as f64);
                let candidate = SpectralPeak2D {
                    kx,
                    ky,
                    k_radial: k_rad,
                    magnitude: mag,
                };
                count = insert_sorted_peak(out, count, candidate);
            }
        }
        debug_assert!(count <= out.len());
        count
    }

    #[verified_engine::verified]
    fn is_non_dc_local_max(&self, x: usize, y: usize, mag: f64) -> bool {
        let (w, h) = (self.width, self.height);
        let (cx, cy) = ((w / 2) as isize, (h / 2) as isize);
        for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
            let nky = (ny as isize) - cy;
            for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                if nx == x && ny == y {
                    continue;
                }
                let nkx = (nx as isize) - cx;
                if nkx * nkx + nky * nky <= self.dc_exclusion_radius_sq {
                    continue;
                }
                let nmag = self.magnitude_spectrum[flatten_2d_index(nx, ny, w)];
                if nmag > mag || (nmag == mag && (ny, nx) < (y, x)) {
                    return false;
                }
            }
        }
        true
    }

    /// Extracts up to `out.len()` strongest local-maximum 2D Fourier modes in the canonical
    /// Hermitian half-plane (including even-grid Nyquist bins, sorted by descending `magnitude`)
    /// with complex phases and zero heap allocations.
    #[verified_engine::verified]
    pub fn extract_top_modes(&self, out: &mut [SpectralMode2D]) -> usize {
        out.fill(SpectralMode2D::default());
        if out.is_empty() {
            return 0;
        }
        let (w, h) = (self.width, self.height);
        let (cx, cy) = ((w / 2) as isize, (h / 2) as isize);
        let mut count = 0_usize;
        for sy in 0..h {
            let ky = (sy as isize) - cy;
            for sx in 0..w {
                let kx = (sx as isize) - cx;
                if kx * kx + ky * ky <= self.dc_exclusion_radius_sq
                    || !is_canonical_half_plane(sx, sy, w, h, kx, ky)
                {
                    continue;
                }
                let mag = self.magnitude_spectrum[flatten_2d_index(sx, sy, w)];
                if !mag.is_finite() || mag <= 1.0e-12 || !self.is_upper_local_maximum(sx, sy, mag) {
                    continue;
                }
                let mode = SpectralMode2D {
                    kx,
                    ky,
                    k_radial: <f64 as ComplexField>::sqrt((kx * kx + ky * ky) as f64),
                    magnitude: mag,
                    phase: self.shifted_bin_phase(sx, sy),
                };
                insert_ranked_mode(out, &mut count, mode);
            }
        }
        debug_assert!(count <= out.len());
        count
    }

    #[verified_engine::verified]
    fn is_upper_local_maximum(&self, sx: usize, sy: usize, mag: f64) -> bool {
        let (w, h) = (self.width as isize, self.height as isize);
        let (cx, cy) = (w / 2, h / 2);
        for dy in -1_isize..=1 {
            let ny = (sy as isize) + dy;
            if ny < 0 || ny >= h {
                continue;
            }
            for dx in -1_isize..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = (sx as isize) + dx;
                if nx < 0 || nx >= w {
                    continue;
                }
                let (nkx, nky) = (nx - cx, ny - cy);
                if nkx * nkx + nky * nky <= self.dc_exclusion_radius_sq {
                    continue;
                }
                let n_mag =
                    self.magnitude_spectrum[flatten_2d_index(nx as usize, ny as usize, self.width)];
                let precedes = (ny, nx) < (sy as isize, sx as isize);
                if (precedes && n_mag >= mag) || (!precedes && n_mag > mag) {
                    return false;
                }
            }
        }
        true
    }

    #[verified_engine::verified]
    fn shifted_bin_phase(&self, sx: usize, sy: usize) -> f64 {
        debug_assert!(sx < self.width && sy < self.height);
        let fx = ifftshift_index(sx, self.width);
        let fy = ifftshift_index(sy, self.height);
        let coeff = self.spatial_complex[flatten_2d_index(fx, fy, self.width)];
        if coeff.re.is_finite() && coeff.im.is_finite() {
            <f64 as RealField>::atan2(coeff.im, coeff.re)
        } else {
            0.0
        }
    }

    /// Fallible companion to [`compute_radial_profile`](Self::compute_radial_profile).
    #[verified_engine::verified]
    pub fn try_compute_radial_profile(
        &self,
        out_bins: &mut [f64],
        counts: &mut [usize],
    ) -> Result<(), math_commons::error::MathError> {
        ensure_eq_math(
            &(out_bins.len()),
            &(counts.len()),
            "compute_radial_profile: equality invariant violated",
        )?;
        out_bins.fill(0.0);
        counts.fill(0);
        if out_bins.is_empty() {
            return Ok(());
        }
        let (w, h) = (self.width, self.height);
        let (cx, cy) = ((w / 2) as f64, (h / 2) as f64);
        let max_bin = out_bins.len() - 1;
        for y in 0..h {
            let dy = (y as f64) - cy;
            for x in 0..w {
                let dx = (x as f64) - cx;
                let r = <f64 as ComplexField>::sqrt(dx * dx + dy * dy);
                let kr = <f64 as RealField>::round(r) as usize;
                if kr <= max_bin {
                    out_bins[kr] += self.magnitude_spectrum[flatten_2d_index(x, y, w)];
                    counts[kr] += 1;
                }
            }
        }
        for (bin, &cnt) in out_bins.iter_mut().zip(counts.iter()) {
            if cnt > 0 {
                *bin /= cnt as f64;
            }
        }
        debug_assert_eq!(out_bins.len(), counts.len());
        Ok(())
    }

    /// Accumulates azimuthally averaged 1D radial spectrum $S(|k|)$ into pre-allocated `out_bins` and `counts`.
    #[verified_engine::verified]
    pub fn compute_radial_profile(&self, out_bins: &mut [f64], counts: &mut [usize]) {
        self.try_compute_radial_profile(out_bins, counts)
            .expect("compute_radial_profile preconditions must hold");
    }
}
