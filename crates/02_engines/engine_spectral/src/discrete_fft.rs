// [cite:engine_spectral]
//! Heap-backed convenience 1D [`FastFourierTransform`] implementing
//! [`math_commons::transforms::SpectralTransform`] over [`OwnedByteArena`] scratch storage.

use alloc::vec::Vec;

use crate::bluestein::{fft_1d_workspace_bytes, try_fft_1d_inplace, try_ifft_1d_inplace};
use crate::error::SpectralError;
use math_commons::transforms::{SpectralTransform, TransformError};
use math_memory::{OwnedByteArena, SolverWorkspace};
use math_scalars::Complex64;

#[inline]
#[verified_engine::verified]
fn map_spectral_to_transform_error(err: SpectralError) -> TransformError {
    match err {
        SpectralError::EmptyInput => TransformError::EmptyInput,
        _ => TransformError::InvalidDimension,
    }
}

/// Reusable arbitrary-length 1D Fast Fourier Transform processor backed by [`OwnedByteArena`].
///
/// ## Mathematical Formulation
/// Evaluates the forward 1D DFT $X_k = \sum_{n=0}^{N-1} x_n e^{-2\pi i k n / N}$ and normalized
/// inverse $x_n = \frac{1}{N} \sum_{k=0}^{N-1} X_k e^{+2\pi i k n / N}$ for any $N \ge 1$ via
/// iterative radix-2 Cooley-Tukey ($N = 2^p$) or Bluestein chirp convolution ($N \ne 2^p$).
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(N \log N)$.
/// - **Space**: $\mathcal{O}(N)$ output vector plus reusable [`OwnedByteArena`] scratch for non-radix-2 $N$.
///
/// ## Error Bounds & Conditioning
/// Unitary scaling up to $1/N$ gives $\mathcal{O}(\varepsilon \log N)$ round-trip error across all lengths.
///
/// # Examples
/// ```rust
/// use engine_spectral::FastFourierTransform;
/// use math_commons::transforms::SpectralTransform;
/// use math_scalars::Complex64;
///
/// let mut fft = FastFourierTransform::new();
/// let mut signal = [Complex64::new(0.0, 0.0); 8];
/// signal[0] = Complex64::new(1.0, 0.0);
/// let spectrum = fft.forward(&signal).unwrap();
/// assert!((spectrum[3].re - 1.0).abs() < 1.0e-12);
/// ```
#[derive(Debug, Clone)]
pub struct FastFourierTransform {
    arena: OwnedByteArena,
}

impl FastFourierTransform {
    /// Creates a new arbitrary-length 1D [`FastFourierTransform`] processor.
    #[inline]
    #[must_use]
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new() -> Self {
        Self {
            arena: OwnedByteArena::new(),
        }
    }

    /// Creates a processor with preallocated scratch arena for transforms up to `max_len`.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn with_capacity(max_len: usize) -> Self {
        let mut fft = Self::new();
        let _ = fft.ensure_capacity(max_len);
        fft
    }

    /// Preallocates internal scratch arena for transforms of length up to `max_len`.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn ensure_capacity(&mut self, max_len: usize) -> Result<(), TransformError> {
        self.ensure_scratch(max_len)
    }

    /// Computes the forward 1D FFT of `input` into caller-owned `output` with **zero heap allocations**
    /// once [`Self::ensure_capacity`] has been called for `input.len()`.
    #[verified_engine::verified]
    pub fn forward_into(
        &mut self,
        input: &[Complex64],
        output: &mut [Complex64],
    ) -> Result<(), TransformError> {
        let len = input.len();
        if len == 0 {
            return Err(TransformError::EmptyInput);
        }
        if output.len() != len {
            return Err(TransformError::InvalidDimension);
        }
        self.arena.reset();
        output.copy_from_slice(input);
        try_fft_1d_inplace(output, &mut self.arena).map_err(map_spectral_to_transform_error)
    }

    /// Computes the normalized inverse 1D FFT of `input` into caller-owned `output` with **zero heap allocations**
    /// once [`Self::ensure_capacity`] has been called for `input.len()`.
    #[verified_engine::verified]
    pub fn inverse_into(
        &mut self,
        input: &[Complex64],
        output: &mut [Complex64],
    ) -> Result<(), TransformError> {
        let len = input.len();
        if len == 0 {
            return Err(TransformError::EmptyInput);
        }
        if output.len() != len {
            return Err(TransformError::InvalidDimension);
        }
        self.arena.reset();
        output.copy_from_slice(input);
        try_ifft_1d_inplace(output, &mut self.arena).map_err(map_spectral_to_transform_error)
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn ensure_scratch(&mut self, n: usize) -> Result<(), TransformError> {
        let req = fft_1d_workspace_bytes::<f64>(n);
        self.arena
            .try_ensure_capacity(req)
            .map_err(|_| TransformError::InvalidDimension)
    }
}

impl Default for FastFourierTransform {
    #[inline]
    #[verified_engine::verified(alloc_ok = "constructor")]
    fn default() -> Self {
        Self::new()
    }
}

impl SpectralTransform for FastFourierTransform {
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn forward(&mut self, input: &[Complex64]) -> Result<Vec<Complex64>, TransformError> {
        let len = input.len();
        if len == 0 {
            return Err(TransformError::EmptyInput);
        }
        self.ensure_scratch(len)?;
        self.arena.reset();
        let mut buffer = input.to_vec();
        try_fft_1d_inplace(&mut buffer, &mut self.arena)
            .map_err(map_spectral_to_transform_error)?;
        debug_assert_eq!(buffer.len(), len);
        Ok(buffer)
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn inverse(&mut self, input: &[Complex64]) -> Result<Vec<Complex64>, TransformError> {
        let len = input.len();
        if len == 0 {
            return Err(TransformError::EmptyInput);
        }
        self.ensure_scratch(len)?;
        self.arena.reset();
        let mut buffer = input.to_vec();
        try_ifft_1d_inplace(&mut buffer, &mut self.arena)
            .map_err(map_spectral_to_transform_error)?;
        debug_assert_eq!(buffer.len(), len);
        Ok(buffer)
    }
}
