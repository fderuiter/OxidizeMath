// [cite:engine_spectral]
#![no_std]
#![doc = include_str!("../README.md")]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(any(test, feature = "std"))]
extern crate std;

#[cfg(all(test, feature = "std"))]
#[global_allocator]
static ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

/// Arbitrary-length 1D Discrete Fourier Transforms via Rabiner, Schafer & Rader (1969) Bluestein chirp convolution.
pub mod bluestein;
/// Zero-padded linear cross-correlation $\operatorname{IFFT}(\overline{S_1}\cdot S_2)$ and signed delay estimation.
pub mod correlation;
/// Arbitrary-spiral and unit-circle zoom-band Bluestein Chirp Z-Transforms (CZT).
pub mod czt;
mod czt_plan;
/// Stack-allocated `#![no_std]` [`SpectralError`] diagnostics.
pub mod error;
/// Arbitrary-length row-major 2D Discrete Fourier Transforms (`width x height`).
pub mod fft2d;
/// Zero-scratch iterative radix-2 Cooley-Tukey 1D FFT and IFFT kernels.
pub mod radix2;
/// Packed Hermitian 1D and 2D Real-to-Complex (`RFFT`) and Complex-to-Real (`IRFFT`) transforms.
pub mod rfft;
/// Exact even- and odd-grid zero-frequency centering (`fftshift` / `ifftshift`).
pub mod shift;
/// Short-Time Fourier Transform (STFT) complex frames and power spectrograms.
pub mod stft;
/// Orthogonal periodic 1D Discrete Wavelet Transforms (Haar and Daubechies-4 `db4`).
pub mod wavelet;
/// Tapered spectral window functions (Rectangular, Hann, and Blackman).
pub mod windows;

/// Pre-allocated 2D FFT spectral analyzer (`SpectralAnalyzer2D`, `SpectralPeak2D`, `SpectralMode2D`).
#[cfg(feature = "alloc")]
pub mod analyzer2d;
#[cfg(feature = "alloc")]
mod analyzer2d_helpers;
/// Heap-backed 1D [`FastFourierTransform`] implementing [`math_commons::transforms::SpectralTransform`].
#[cfg(feature = "alloc")]
pub mod discrete_fft;

#[cfg(feature = "alloc")]
pub use analyzer2d::{SpectralAnalyzer2D, SpectralMode2D, SpectralPeak2D};
pub use bluestein::{
    fft_1d_max_workspace_bytes, fft_1d_workspace_bytes, try_fft_1d_inplace,
    try_fft_1d_interleaved_raw_inplace, try_fft_1d_raw_inplace, try_ifft_1d_inplace,
};
pub use correlation::{
    cross_correlate_padded_len, cross_correlate_workspace_bytes, try_cross_correlate_real,
    try_estimate_time_delay,
};
#[cfg(feature = "alloc")]
pub use czt::CztPlan;
pub use czt::{
    CztPlanRef, czt_plan_storage_len, czt_plan_workspace_bytes, czt_workspace_bytes, try_czt,
    try_czt_zoom_band,
};
#[cfg(feature = "alloc")]
pub use discrete_fft::FastFourierTransform;
pub use error::SpectralError;
pub use fft2d::{
    fft_2d_workspace_bytes, try_fft_2d_inplace, try_fft_2d_interleaved_raw_inplace,
    try_fft_2d_raw_inplace, try_ifft_2d_inplace,
};
#[cfg(feature = "alloc")]
pub use math_memory::OwnedByteArena;
pub use math_memory::SolverWorkspace;
pub use radix2::{
    try_fft_radix2_inplace, try_fft_radix2_interleaved_inplace,
    try_fft_radix2_interleaved_raw_inplace, try_fft_radix2_raw_inplace, try_ifft_radix2_inplace,
};
pub use rfft::{
    irfft_1d_workspace_bytes, irfft_2d_workspace_bytes, rfft_1d_workspace_bytes,
    rfft_2d_workspace_bytes, try_irfft_1d, try_irfft_2d, try_rfft_1d, try_rfft_2d,
};
pub use shift::{
    fftshift_index, ifftshift_index, signed_mode_index, try_fftshift_1d, try_fftshift_2d,
    try_ifftshift_1d, try_ifftshift_2d,
};
pub use stft::{stft_num_frames, stft_workspace_bytes, try_stft, try_stft_power};
pub use wavelet::{
    WaveletKind, dwt_1d_workspace_bytes, try_dwt_1d, try_dwt_1d_step, try_idwt_1d, try_idwt_1d_step,
};
pub use windows::{
    WindowKind, blackman_harris_periodic_weight, blackman_harris_weight, blackman_periodic_weight,
    blackman_weight, hamming_periodic_weight, hamming_weight, hann_periodic_weight, hann_weight,
    kaiser_weight, try_apply_kaiser_window_inplace, try_apply_window_inplace,
    try_fill_kaiser_window, try_fill_window, window_weight,
};

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_advanced;
#[cfg(test)]
mod tests_czt_plan;
