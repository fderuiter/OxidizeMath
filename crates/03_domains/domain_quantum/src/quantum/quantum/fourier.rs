use crate::quantum::quantum::types::{QuantumOperator, QuantumState};
use engine_linalg::DenseMatrix as DMatrix;
use engine_spectral::{
    SpectralError, fft_1d_workspace_bytes, try_fft_1d_inplace, try_ifft_1d_inplace,
};
use math_memory::{OwnedByteArena, SolverWorkspace};
use math_scalars::Complex;

/// Applies the unitary Quantum Fourier Transform (QFT) in-place to `state` in $\mathcal{O}(N \log N)$
/// using [`engine_spectral`], scaling by $1 / \sqrt{N}$ to preserve $\|\psi\|_2 = 1$.
///
/// ## Mathematical Formulation
/// $$\tilde{\psi}_j = \frac{1}{\sqrt{N}} \sum_{k=0}^{N-1} \psi_k e^{-i 2\pi j k / N}.$$
///
/// ## Complexity
/// - **Time**: $\mathcal{O}(N \log N)$ via radix-2 Cooley-Tukey or Bluestein FFT.
/// - **Space**: $\mathcal{O}(N)$ arena scratch bytes.
///
/// ## Error Bounds & Conditioning
/// Unitary operator ($\kappa_2 = 1$); preserves state norm to $\mathcal{O}(\varepsilon_{\text{mach}} \log N)$.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn try_qft_state_in_place(state: &mut QuantumState) -> Result<(), SpectralError> {
    let slice = state.vector.as_mut_slice();
    let n = slice.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if n == 1 {
        return Ok(());
    }
    let ws_bytes = fft_1d_workspace_bytes::<f64>(n);
    if ws_bytes == usize::MAX {
        return Err(SpectralError::ArithmeticOverflow);
    }
    let mut arena = OwnedByteArena::try_with_capacity(ws_bytes)?;
    try_fft_1d_inplace(slice, &mut arena)?;
    let scale = 1.0 / (n as f64).sqrt();
    for amp in slice.iter_mut() {
        *amp *= scale;
    }
    Ok(())
}

/// Applies the unitary Inverse Quantum Fourier Transform (IQFT) in-place to `state` in
/// $\mathcal{O}(N \log N)$ using [`engine_spectral`], scaling by $\sqrt{N}$ after the $1/N$-normalized IFFT.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn try_iqft_state_in_place(state: &mut QuantumState) -> Result<(), SpectralError> {
    let slice = state.vector.as_mut_slice();
    let n = slice.len();
    if n == 0 {
        return Err(SpectralError::EmptyInput);
    }
    if n == 1 {
        return Ok(());
    }
    let ws_bytes = fft_1d_workspace_bytes::<f64>(n);
    if ws_bytes == usize::MAX {
        return Err(SpectralError::ArithmeticOverflow);
    }
    let mut arena = OwnedByteArena::try_with_capacity(ws_bytes)?;
    try_ifft_1d_inplace(slice, &mut arena)?;
    let scale = (n as f64).sqrt();
    for amp in slice.iter_mut() {
        *amp *= scale;
    }
    Ok(())
}

/// Creates a unitary Discrete Fourier Transform (DFT) operator via [`engine_spectral`].
///
/// Transforms a state vector from the position basis to the momentum basis:
/// $$F_{jk} = \frac{1}{\sqrt{N}} e^{-i 2\pi j k / N}.$$
///
/// # Arguments
/// * `n` - The dimension of the Hilbert space.
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn dft_operator(n: usize) -> QuantumOperator {
    if n == 0 {
        return QuantumOperator::new(DMatrix::zeros(0, 0));
    }
    let mut matrix = DMatrix::from_element(n, n, Complex::new(0.0, 0.0));
    if n == 1 {
        matrix[(0, 0)] = Complex::new(1.0, 0.0);
        return QuantumOperator::new(matrix);
    }
    let normalization = 1.0 / (n as f64).sqrt();
    let ws_bytes = fft_1d_workspace_bytes::<f64>(n);
    let mut arena = OwnedByteArena::with_capacity(ws_bytes);
    for col in 0..n {
        let col_slice = &mut matrix.as_mut_slice()[col * n..(col + 1) * n];
        col_slice[col] = Complex::new(normalization, 0.0);
        arena.reset();
        let _ = try_fft_1d_inplace(col_slice, &mut arena);
    }
    QuantumOperator::new(matrix)
}

/// Creates the unitary Inverse Discrete Fourier Transform (IDFT) operator.
///
/// Transforms a state vector from the momentum basis to the position basis.
#[verified_engine::verified]
pub fn idft_operator(n: usize) -> QuantumOperator {
    let dft = dft_operator(n);
    QuantumOperator::new(dft.matrix.adjoint())
}
