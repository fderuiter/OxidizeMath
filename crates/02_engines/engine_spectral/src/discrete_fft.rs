// [cite:engine_spectral]
//! Heap-backed convenience 1D [`FastFourierTransform`] implementing
//! [`math_commons::transforms::SpectralTransform`] over [`OwnedByteArena`] scratch storage.

use alloc::vec::Vec;

use crate::bluestein::{
    fft_1d_max_workspace_bytes, fft_1d_workspace_bytes, try_fft_1d_inplace, try_ifft_1d_inplace,
};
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
        let req = fft_1d_max_workspace_bytes::<f64>(max_len);
        self.arena
            .try_ensure_capacity(req)
            .map_err(|_| TransformError::InvalidDimension)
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

    /// Evaluates the forward 1D DFT in place on `buffer` with zero heap allocations for
    /// power-of-two lengths (and reusing the internal [`OwnedByteArena`] for non-radix-2 lengths).
    ///
    /// ## Mathematical Formulation
    /// Replaces $x_n$ with $X_k = \sum_{n=0}^{N-1} x_n e^{-2\pi i k n / N}$ for $k \in \{0, \dots, N-1\}$.
    ///
    /// ## Complexity
    /// - **Time**: $\mathcal{O}(N \log N)$ ($N \log_2 N$ butterfly half-steps for power-of-two $N$).
    /// - **Space**: $\mathcal{O}(1)$ extra heap allocations on radix-2 inputs; $\mathcal{O}(N)$ arena scratch otherwise.
    ///
    /// ## Error Bounds & Conditioning
    /// Relative backward error is bounded by $\mathcal{O}(\varepsilon_{\text{mach}} \log N)$.
    ///
    /// # Examples
    /// ```rust
    /// use engine_spectral::FastFourierTransform;
    /// use math_scalars::Complex64;
    ///
    /// let mut fft = FastFourierTransform::new();
    /// let mut buf = [Complex64::new(0.0, 0.0); 8];
    /// buf[0] = Complex64::new(1.0, 0.0);
    /// fft.forward_in_place(&mut buf).unwrap();
    /// assert!((buf[3].re - 1.0).abs() < 1.0e-12);
    /// ```
    #[verified_engine::verified]
    pub fn forward_in_place(&mut self, buffer: &mut [Complex64]) -> Result<(), TransformError> {
        let len = buffer.len();
        if len == 0 {
            return Err(TransformError::EmptyInput);
        }
        let req = fft_1d_workspace_bytes::<f64>(len);
        if req > self.arena.byte_capacity() {
            self.arena
                .try_ensure_capacity(req)
                .map_err(|_| TransformError::InvalidDimension)?;
        }
        self.arena.reset();
        try_fft_1d_inplace(buffer, &mut self.arena).map_err(map_spectral_to_transform_error)?;
        debug_assert_eq!(buffer.len(), len);
        Ok(())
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

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::TAU;

    #[test]
    fn forward_in_place_n64_matches_forward_with_zero_allocs() {
        let n = 64usize;
        let mut fft = FastFourierTransform::new();
        let signal: Vec<Complex64> = (0..n)
            .map(|k| {
                let t = (k as f64) / (n as f64);
                Complex64::new((TAU * 3.0 * t).cos() + 0.5 * (TAU * 7.0 * t).sin(), 0.0)
            })
            .collect();
        let expected = fft.forward(&signal).expect("forward N=64");
        let mut buf = signal.clone();
        // Warm workspace once, then assert zero heap allocations during forward_in_place.
        fft.forward_in_place(&mut buf).expect("warmup N=64");
        buf.copy_from_slice(&signal);
        verified_engine::allocator::reset_thread_alloc_stats();
        fft.forward_in_place(&mut buf)
            .expect("in-place N=64 succeeds");
        let (allocs, _) = verified_engine::allocator::thread_alloc_stats();
        assert_eq!(allocs, 0, "forward_in_place must perform 0 heap allocs");
        for (got, exp) in buf.iter().zip(expected.iter()) {
            assert!((got - exp).norm() < 1.0e-11);
        }
    }

    #[test]
    fn with_capacity_power_of_two_preallocates_for_odd_forward_and_inverse_into() {
        let mut fft = FastFourierTransform::with_capacity(64);
        for n in [17_usize, 63_usize] {
            let signal: Vec<Complex64> = (0..n)
                .map(|k| {
                    let t = (k as f64) / (n as f64);
                    Complex64::new((TAU * 2.0 * t).cos(), 0.5 * (TAU * 5.0 * t).sin())
                })
                .collect();
            let mut spec = alloc::vec![Complex64::new(0.0, 0.0); n];
            let mut recon = alloc::vec![Complex64::new(0.0, 0.0); n];

            verified_engine::allocator::reset_thread_alloc_stats();
            fft.forward_into(&signal, &mut spec)
                .expect("forward_into odd len after pow2 with_capacity");
            fft.inverse_into(&spec, &mut recon)
                .expect("inverse_into odd len after pow2 with_capacity");
            let (allocs, _) = verified_engine::allocator::thread_alloc_stats();
            assert_eq!(allocs, 0, "preallocated odd-length FFT must not allocate");
            for (got, exp) in recon.iter().zip(signal.iter()) {
                assert!((got - exp).norm() < 1.0e-11);
            }
        }
    }
}
