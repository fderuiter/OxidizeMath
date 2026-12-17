// [cite:quantum_mechanics]
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use math_scalars::Complex;
use scientific_metadata::theory::TheoryDescribable;
use std::collections::HashMap;

/// Represents the state of a quantum system as a vector in a Hilbert space.
///
/// In quantum mechanics, the state of a system is described by a state vector |\psi\rangle
/// belonging to a complex Hilbert space. The state vector contains all the information
/// about the system.
///
/// The probability of finding the system in a particular state is related to the
/// square of the absolute value of the vector's components (Born Rule).
#[derive(Clone, Debug)]
pub struct QuantumState {
    /// The complex vector representing the state |\psi\rangle.
    pub vector: DVector<Complex<f64>>,
}

impl TheoryDescribable for QuantumState {
    #[verified_engine::verified(alloc_ok = "formatter")]
    fn theory_description(&self) -> String {
        // Use a heuristic to detect the |0> spin state
        if self.vector.len() == 2
            && self.vector[0].re == 1.0
            && self.vector[0].im == 0.0
            && self.vector[1].re == 0.0
            && self.vector[1].im == 0.0
        {
            "|0> spin state".to_string()
        } else {
            "Quantum state vector".to_string()
        }
    }

    #[verified_engine::verified(alloc_ok = "formatter")]
    fn phonetic_description(&self) -> String {
        if self.vector.len() == 2
            && self.vector[0].re == 1.0
            && self.vector[0].im == 0.0
            && self.vector[1].re == 0.0
            && self.vector[1].im == 0.0
        {
            "Ket zero spin state".to_string()
        } else {
            "Quantum state vector".to_string()
        }
    }

    #[verified_engine::verified(alloc_ok = "formatter")]
    fn theory_citation(&self) -> String {
        "Griffiths, D. J., & Schroeter, D. F. (2018). Introduction to Quantum Mechanics (3rd ed.). Cambridge University Press.".to_string()
    }

    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn available_descriptions(&self) -> HashMap<String, String> {
        let mut map = HashMap::new();
        map.insert("|0>".to_string(), "|0> spin state".to_string());
        map.insert("default".to_string(), "Quantum state vector".to_string());
        map
    }
}

impl QuantumState {
    /// Returns the |0> spin state (spin up along Z)
    pub fn spin_zero() -> Self {
        let zero = Complex::new(0.0, 0.0);
        let one = Complex::new(1.0, 0.0);
        Self::new(DVector::from_vec(vec![one, zero]))
    }

    /// Creates a new QuantumState from a vector of complex numbers.
    ///
    /// # Arguments
    /// * `vector` - A `DVector<Complex<f64>>` representing the state.
    #[verified_engine::verified]
    pub fn new(vector: DVector<Complex<f64>>) -> Self {
        Self { vector }
    }

    /// Calculates the norm (magnitude) of the state vector.
    ///
    /// \sqrt{\langle\psi|\psi\rangle}
    #[verified_engine::verified]
    pub fn norm(&self) -> f64 {
        self.vector.norm()
    }

    /// Normalizes the state vector so that its norm is 1.
    ///
    /// |\psi'\rangle = \frac{|\psi\rangle}{\sqrt{\langle\psi|\psi\rangle}}
    ///
    /// Returns a new QuantumState.
    pub fn normalize(&self) -> Self {
        let norm = self.norm();
        if norm == 0.0 {
            // Can't normalize zero vector, return as is or handle error.
            // Returning as is for now, but in QM this is invalid state.
            return self.clone();
        }
        Self {
            // Need to divide by complex or scale by 1/norm
            // Using a reference avoids an unnecessary heap allocation of the intermediate vector
            vector: &self.vector / Complex::new(norm, 0.0),
        }
    }

    /// Normalizes the state vector in place so that its norm is 1, without heap allocations.
    ///
    /// |\psi'\rangle = \frac{|\psi\rangle}{\sqrt{\langle\psi|\psi\rangle}}
    ///
    /// Leaves zero-norm vectors unchanged.
    #[verified_engine::verified]
    pub fn normalize_in_place(&mut self) {
        let norm = self.norm();
        if norm == 0.0 {
            return;
        }
        self.vector /= Complex::new(norm, 0.0);
    }

    /// Calculates the inner product with another state (Bra-Ket notation: \langle\phi|\psi\rangle).
    ///
    /// This is equivalent to the dot product of the conjugate transpose of `other` (Bra)
    /// with `self` (Ket). Note: In physics notation <phi|psi>, phi is the bra.
    /// Here `self.inner_product(&other)` computes <self|other>.
    ///
    /// # Arguments
    /// * `other` - The Ket vector |\phi\rangle (argument).
    ///
    /// # Returns
    /// The complex scalar result of \langle\psi|\phi\rangle.
    #[verified_engine::verified]
    pub fn inner_product(&self, other: &QuantumState) -> Complex<f64> {
        self.vector.dotc(&other.vector)
    }

    /// Returns the probability density of the state.
    ///
    /// For a discrete state vector, this returns a vector of real probabilities
    /// corresponding to each basis state: P_i = |\psi_i|^2.
    pub fn probability_density(&self) -> DVector<f64> {
        self.vector.map(|c| c.norm_sqr())
    }

    /// Fallibly writes the Born probability density $P_i = |\psi_i|^2$ into `out` without heap allocations.
    #[verified_engine::verified]
    pub fn try_probability_density_in_place(
        &self,
        out: &mut [f64],
    ) -> Result<(), crate::quantum::quantum::QuantumError> {
        if out.len() != self.vector.len() {
            return Err(crate::quantum::quantum::QuantumError::DimensionMismatch {
                context: "probability_density_in_place",
                expected: self.vector.len(),
                actual: out.len(),
            });
        }
        for (dst, amp) in out.iter_mut().zip(self.vector.as_slice().iter()) {
            *dst = amp.norm_sqr();
        }
        debug_assert_eq!(out.len(), self.vector.len());
        Ok(())
    }

    /// Writes the Born probability density $P_i = |\psi_i|^2$ into `out` without heap allocations; prefer [`Self::try_probability_density_in_place`].
    ///
    /// # Panics
    /// Panics if `out.len() != self.vector.len()`.
    #[verified_engine::verified]
    pub fn probability_density_in_place(&self, out: &mut [f64]) {
        self.try_probability_density_in_place(out)
            .expect("Output slice length must match quantum state vector length");
    }

    /// Projects the complex state vector onto the first `M` discrete orthonormal
    /// standing-wave spatial eigenmodes `<phi_m | psi>` without heap allocation,
    /// preserving complex amplitudes and phases prior to Born-rule norm collapse.
    #[verified_engine::verified]
    #[must_use]
    pub fn project_spatial_modes<const M: usize>(&self) -> [Complex<f64>; M] {
        let mut modes = [Complex::new(0.0, 0.0); M];
        let n = self.vector.len();
        if n == 0 || M == 0 {
            return modes;
        }
        let denom = (n + 1) as f64;
        let norm_factor = (2.0 / denom).sqrt();
        for (m, slot) in modes.iter_mut().enumerate() {
            if m >= n {
                break;
            }
            let k_pi = ((m + 1) as f64) * core::f64::consts::PI / denom;
            let mut acc = Complex::new(0.0, 0.0);
            for (j, amp) in self.vector.iter().enumerate() {
                let basis = norm_factor * (((j + 1) as f64) * k_pi).sin();
                acc += (*amp) * basis;
            }
            *slot = acc;
        }
        modes
    }
}

/// Represents a linear operator acting on the Hilbert space.
///
/// In quantum mechanics, physical observables are represented by linear operators.
/// Hermitian operators correspond to measurable quantities.
#[derive(Clone, Debug)]
pub struct QuantumOperator {
    /// The complex matrix representing the operator \hat{A}.
    pub matrix: DMatrix<Complex<f64>>,
}

impl QuantumOperator {
    /// Creates a new QuantumOperator from a complex matrix.
    #[verified_engine::verified]
    pub fn new(matrix: DMatrix<Complex<f64>>) -> Self {
        Self { matrix }
    }

    /// Checks if the operator is Hermitian (Self-adjoint) with zero heap allocations.
    ///
    /// \hat{A} = \hat{A}^\dagger
    #[verified_engine::verified]
    pub fn is_hermitian(&self, tolerance: f64) -> bool {
        let n = self.matrix.nrows();
        if n != self.matrix.ncols() || !tolerance.is_finite() {
            return false;
        }
        let mut diff_norm_sq = 0.0_f64;
        for c in 0..n {
            for r in 0..n {
                let diff = self.matrix[(r, c)] - self.matrix[(c, r)].conj();
                diff_norm_sq += diff.norm_sqr();
            }
        }
        diff_norm_sq.sqrt() < tolerance
    }

    /// Fallibly calculates the expectation value $\langle \psi | \hat{A} | \psi \rangle$ with zero heap allocations.
    ///
    /// # Errors
    /// Returns [`crate::quantum::quantum::QuantumError::DimensionMismatch`] if `self.matrix` is not
    /// square with dimension matching `state.vector.len()`.
    #[verified_engine::verified]
    pub fn try_expectation_value(
        &self,
        state: &QuantumState,
    ) -> Result<Complex<f64>, crate::quantum::quantum::QuantumError> {
        use crate::quantum::quantum::QuantumError;
        let n = state.vector.len();
        if self.matrix.nrows() != n {
            return Err(QuantumError::DimensionMismatch {
                context: "expectation_value_rows",
                expected: n,
                actual: self.matrix.nrows(),
            });
        }
        if self.matrix.ncols() != n {
            return Err(QuantumError::DimensionMismatch {
                context: "expectation_value_cols",
                expected: n,
                actual: self.matrix.ncols(),
            });
        }
        let psi = state.vector.as_slice();
        let mat = self.matrix.as_slice();
        let mut acc = Complex::new(0.0, 0.0);
        for (r, &psi_r) in psi.iter().enumerate() {
            let row = &mat[r * n..(r + 1) * n];
            let mut row_sum = Complex::new(0.0, 0.0);
            for (&a_rc, &psi_c) in row.iter().zip(psi.iter()) {
                row_sum += a_rc * psi_c;
            }
            acc += psi_r.conj() * row_sum;
        }
        Ok(acc)
    }

    /// Calculates the expectation value of the operator for a given state with zero heap allocations;
    /// prefer [`Self::try_expectation_value`].
    ///
    /// \langle \hat{A} \rangle = \langle \psi | \hat{A} | \psi \rangle
    #[verified_engine::verified]
    pub fn expectation_value(&self, state: &QuantumState) -> Complex<f64> {
        self.try_expectation_value(state)
            .expect("Operator dimensions must match state dimension")
    }

    /// Calculates the commutator with another operator.
    ///
    /// [\hat{A}, \hat{B}] = \hat{A}\hat{B} - \hat{B}\hat{A}
    pub fn commutator(&self, other: &QuantumOperator) -> QuantumOperator {
        let ab = &self.matrix * &other.matrix;
        let ba = &other.matrix * &self.matrix;
        QuantumOperator { matrix: ab - ba }
    }

    /// Writes the commutator $[\hat{A}, \hat{B}] = \hat{A}\hat{B} - \hat{B}\hat{A}$ into `out`
    /// without heap allocations.
    ///
    /// # Errors
    /// Returns [`crate::quantum::quantum::QuantumError::DimensionMismatch`] if `self`, `other`,
    /// or `out` are not square matrices of identical dimension.
    #[verified_engine::verified]
    pub fn commutator_into(
        &self,
        other: &QuantumOperator,
        out: &mut QuantumOperator,
    ) -> Result<(), crate::quantum::quantum::QuantumError> {
        use crate::quantum::quantum::QuantumError;
        let n = self.matrix.nrows();
        if self.matrix.ncols() != n {
            return Err(QuantumError::DimensionMismatch {
                context: "commutator_into_lhs_square",
                expected: n,
                actual: self.matrix.ncols(),
            });
        }
        if other.matrix.nrows() != n || other.matrix.ncols() != n {
            return Err(QuantumError::DimensionMismatch {
                context: "commutator_into_rhs_shape",
                expected: n,
                actual: other.matrix.nrows().max(other.matrix.ncols()),
            });
        }
        if out.matrix.nrows() != n || out.matrix.ncols() != n {
            return Err(QuantumError::DimensionMismatch {
                context: "commutator_into_out_shape",
                expected: n,
                actual: out.matrix.nrows().max(out.matrix.ncols()),
            });
        }
        for c in 0..n {
            for r in 0..n {
                let mut sum = Complex::new(0.0, 0.0);
                for k in 0..n {
                    sum += self.matrix[(r, k)] * other.matrix[(k, c)]
                        - other.matrix[(r, k)] * self.matrix[(k, c)];
                }
                out.matrix[(r, c)] = sum;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_project_spatial_modes_orthonormal_and_phase_preserving() {
        let n = 31usize;
        let denom = (n + 1) as f64;
        let norm = (2.0 / denom).sqrt();
        let phase = Complex::from_polar(1.0, 0.75);
        let vec = DVector::from_fn(n, |j| {
            let s1 = norm * (((j + 1) as f64) * std::f64::consts::PI / denom).sin();
            let s3 = norm * (3.0 * ((j + 1) as f64) * std::f64::consts::PI / denom).sin();
            Complex::new(0.6 * s1, 0.0) + phase * (0.8 * s3)
        });
        let state = QuantumState::new(vec);
        let modes = state.project_spatial_modes::<4>();
        assert!((modes[0].re - 0.6).abs() < 1e-12);
        assert!(modes[0].im.abs() < 1e-12);
        assert!(modes[1].norm() < 1e-12);
        assert!((modes[2] - phase * 0.8).norm() < 1e-12);
        assert!(modes[3].norm() < 1e-12);
    }

    #[test]
    fn test_project_spatial_modes_empty_and_oversized_basis() {
        let empty = QuantumState::new(DVector::zeros(0));
        let empty_modes = empty.project_spatial_modes::<3>();
        assert_eq!(empty_modes, [Complex::new(0.0, 0.0); 3]);

        let spin = QuantumState::spin_zero();
        let spin_modes = spin.project_spatial_modes::<4>();
        assert!(spin_modes[0].re > 0.5);
        assert_eq!(spin_modes[2], Complex::new(0.0, 0.0));
        assert_eq!(spin_modes[3], Complex::new(0.0, 0.0));
    }

    #[test]
    fn test_operator_hermitian_expectation_commutator_into_zero_allocations() {
        use crate::quantum::quantum::spin::{sigma_x, sigma_y, sigma_z};
        use verified_engine::engine::VerifiedEngine;

        let sx = sigma_x();
        let sy = sigma_y();
        let sz = sigma_z();
        let psi = QuantumState::spin_zero();
        let mut comm = QuantumOperator::new(DMatrix::zeros(2, 2));

        let _guard = crate::VERIFIED_ALLOC_TEST_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let ((is_h, exp_z, ok_c), metrics) = VerifiedEngine::run_verified(|| {
            let h = sx.is_hermitian(1e-12);
            let ez = sz.expectation_value(&psi);
            let res = sx.commutator_into(&sy, &mut comm);
            (h, ez, res.is_ok())
        });
        drop(_guard);

        assert!(is_h);
        assert!((exp_z - Complex::new(1.0, 0.0)).norm() < 1e-12);
        assert!(ok_c);
        // [sigma_x, sigma_y] = 2i * sigma_z
        let expected = &sz.matrix * Complex::new(0.0, 2.0);
        assert!((&comm.matrix - &expected).norm() < 1e-12);
        assert!(metrics.function_calls >= 3);
    }
}
