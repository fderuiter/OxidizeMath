//! MUSIC (Multiple Signal Classification) Algorithm for FMCW Radar.
//!
//! This module implements the "Math" Solution: Super-Resolution processing.
//! It allows distinguishing between reflection points (e.g., skin vs. clothes) closer than the
//! physical range resolution limit ($\Delta R = c/2B$) by exploiting the eigen-structure of the
//! signal covariance matrix.

use crate::error::RadarError;
use engine_linalg::{
    DenseMatrix, LinalgError, LinalgWorkspace, MatrixViewMut, RowCol, hermitian_eigen_jacobi,
    hermitian_eigen_workspace_len, mat_idx,
};
use math_scalars::Complex;
use std::sync::{Mutex, OnceLock};

mod sweep;

use sweep::{CachedCztSweep, CompactSubspace, RangeSweepParams, compute_projection_autocorr};

/// Implements the MUSIC algorithm for high-resolution range estimation.
pub struct MusicEstimator {
    /// Number of signal snapshots (chirps) to estimate covariance.
    snapshot_count: usize,
    /// Number of samples per chirp ($N$).
    samples_per_chirp: usize,
    /// Estimated number of targets/signals ($P$).
    signal_subspace_dim: usize,
    /// Preallocated flat ring buffer of `snapshot_count * samples_per_chirp` complex samples.
    snapshots: Vec<Complex<f64>>,
    /// Number of snapshots currently stored in the ring buffer (`<= snapshot_count`).
    snapshot_len: usize,
    /// Next slot index to overwrite once the ring buffer is full.
    snapshot_head: usize,
    /// Running row-major Hermitian sum $\sum_k x_k x_k^H$ of length $N^2$.
    covariance_sum: Vec<Complex<f64>>,
    /// Cached compact orthonormal subspace basis invalidated on snapshot mutation.
    cached_subspace: OnceLock<CompactSubspace>,
    /// Cached Bluestein CZT plan and scratch buffers reused across repeated sweeps.
    cached_czt: Mutex<Option<CachedCztSweep>>,
}

impl MusicEstimator {
    /// Creates a new MUSIC Estimator.
    ///
    /// # Arguments
    ///
    /// * `samples_per_chirp` - Length of the FMCW chirp ($N$).
    /// * `smoothing_factor` - Number of snapshots to average for covariance matrix stability (e.g., 10).
    /// * `num_targets` - Expected number of reflecting surfaces (e.g., 1 for just skin, 2 for skin+clothes).
    ///
    /// # Errors
    /// Returns `RadarError::InvalidConfiguration` if parameters are invalid.
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new(
        samples_per_chirp: usize,
        smoothing_factor: usize,
        num_targets: usize,
    ) -> Result<Self, RadarError> {
        if samples_per_chirp == 0 {
            return Err(RadarError::InvalidConfiguration(
                "samples_per_chirp must be > 0".into(),
            ));
        }
        if smoothing_factor == 0 {
            return Err(RadarError::InvalidConfiguration(
                "smoothing_factor must be > 0".into(),
            ));
        }
        if num_targets == 0 || num_targets >= samples_per_chirp {
            return Err(RadarError::InvalidConfiguration(format!(
                "num_targets {} must be > 0 and < samples_per_chirp {}",
                num_targets, samples_per_chirp
            )));
        }
        let ring_len = smoothing_factor
            .checked_mul(samples_per_chirp)
            .ok_or_else(|| {
                RadarError::InvalidConfiguration("snapshot buffer size overflow".into())
            })?;
        let cov_len = samples_per_chirp
            .checked_mul(samples_per_chirp)
            .ok_or_else(|| {
                RadarError::InvalidConfiguration("covariance buffer size overflow".into())
            })?;

        Ok(Self {
            snapshot_count: smoothing_factor,
            samples_per_chirp,
            signal_subspace_dim: num_targets,
            snapshots: vec![Complex::new(0.0, 0.0); ring_len],
            snapshot_len: 0,
            snapshot_head: 0,
            covariance_sum: vec![Complex::new(0.0, 0.0); cov_len],
            cached_subspace: OnceLock::new(),
            cached_czt: Mutex::new(None),
        })
    }

    /// Adds a chirp snapshot to the estimator.
    ///
    /// Once enough snapshots are collected, the covariance matrix is robust.
    /// Ideally, call `compute_spectrum` after filling the buffer.
    #[verified_engine::verified]
    pub fn add_snapshot(&mut self, chirp: &[Complex<f64>]) -> Result<(), RadarError> {
        if chirp.len() != self.samples_per_chirp {
            return Err(RadarError::Math(
                math_commons::error::MathError::DimensionMismatch {
                    expected: math_commons::math_kernel::types::Dimension(self.samples_per_chirp),
                    actual: math_commons::math_kernel::types::Dimension(chirp.len()),
                },
            ));
        }
        let _ = self.cached_subspace.take();
        let n = self.samples_per_chirp;

        if self.snapshot_len >= self.snapshot_count {
            let start = self.snapshot_head * n;
            let evicted_finite = is_all_finite(&self.snapshots[start..start + n]);
            if evicted_finite {
                accumulate_hermitian_outer(
                    &mut self.covariance_sum,
                    &self.snapshots[start..start + n],
                    -1.0,
                );
            }
            self.snapshots[start..start + n].copy_from_slice(chirp);
            self.snapshot_head = (self.snapshot_head + 1) % self.snapshot_count;
            if evicted_finite {
                accumulate_hermitian_outer(&mut self.covariance_sum, chirp, 1.0);
            } else {
                self.rebuild_covariance_sum();
            }
            return Ok(());
        }

        let start = self.snapshot_len * n;
        self.snapshots[start..start + n].copy_from_slice(chirp);
        self.snapshot_len += 1;
        accumulate_hermitian_outer(&mut self.covariance_sum, chirp, 1.0);
        Ok(())
    }

    /// Recomputes `covariance_sum` in place from buffered snapshots (used after evicting non-finite data).
    #[verified_engine::verified]
    fn rebuild_covariance_sum(&mut self) {
        self.covariance_sum.fill(Complex::new(0.0, 0.0));
        let n = self.samples_per_chirp;
        for idx in 0..self.snapshot_len {
            let start = idx * n;
            accumulate_hermitian_outer(
                &mut self.covariance_sum,
                &self.snapshots[start..start + n],
                1.0,
            );
        }
    }

    /// Computes the MUSIC Pseudospectrum over a range of distances.
    ///
    /// $$ P(R) = \frac{1}{a(R)^H E_n E_n^H a(R)} $$
    ///
    /// # Arguments
    ///
    /// * `start_range` - Start distance in meters.
    /// * `end_range` - End distance in meters.
    /// * `step_range` - Resolution step in meters (e.g., 0.001 for 1mm).
    /// * `bandwidth` - Radar bandwidth ($B$) in Hz.
    /// * `c` - Speed of light (default ~3e8).
    ///
    /// # Returns
    ///
    /// A vector of `(Range, Power)` tuples.
    ///
    /// # Examples
    ///
    /// ```rust
    /// # use domain_engineering::__doctest_facade as math_explorer;
    /// use math_explorer::engineering::radar::super_resolution::MusicEstimator;
    /// use math_explorer::num_complex::Complex;
    ///
    /// // Initialize estimator for 1 target with 4 samples per chirp and 2 snapshots smoothing.
    /// let mut estimator = MusicEstimator::new(4, 2, 1).unwrap();
    ///
    /// // Provide simulated chirp data (e.g., reflections)
    /// let chirp1 = vec![Complex::new(1.0, 0.0), Complex::new(0.0, 1.0), Complex::new(-1.0, 0.0), Complex::new(0.0, -1.0)];
    /// let chirp2 = vec![Complex::new(0.9, 0.1), Complex::new(-0.1, 0.9), Complex::new(-0.9, -0.1), Complex::new(0.1, -0.9)];
    ///
    /// estimator.add_snapshot(&chirp1).unwrap();
    /// estimator.add_snapshot(&chirp2).unwrap();
    ///
    /// // Compute the spectrum
    /// let bandwidth = 1.5e9; // 1.5 GHz
    /// let c = 3e8;           // Speed of light
    /// let spectrum = estimator.compute_spectrum(0.0, 1.0, 0.1, bandwidth, c).unwrap();
    ///
    /// assert_eq!(spectrum.len(), 11); // 0.0 to 1.0 with 0.1 step inclusive
    /// ```
    #[verified_engine::verified]
    pub fn compute_spectrum(
        &self,
        start_range: f64,
        end_range: f64,
        step_range: f64,
        bandwidth: f64,
        c: f64,
    ) -> Result<Vec<(f64, f64)>, RadarError> {
        if self.snapshot_len < self.snapshot_count {
            return Err(RadarError::InsufficientSnapshots {
                required: self.snapshot_count,
                actual: self.snapshot_len,
            });
        }
        if step_range <= 0.0 {
            return Err(RadarError::InvalidConfiguration(
                "step_range must be > 0".into(),
            ));
        }
        if start_range > end_range {
            return Err(RadarError::InvalidConfiguration(
                "start_range must be <= end_range".into(),
            ));
        }

        let params = RangeSweepParams {
            start_range,
            end_range,
            step_range,
            bandwidth,
            c,
        };
        if let Some(subspace) = self.cached_subspace.get() {
            debug_assert!(subspace.basis_t.nrows() <= self.samples_per_chirp / 2);
            return Ok(subspace.evaluate_range_sweep(&params, &self.cached_czt));
        }

        let subspace = self.extract_compact_subspace()?;
        debug_assert!(subspace.basis_t.nrows() <= self.samples_per_chirp / 2);
        let spectrum = subspace.evaluate_range_sweep(&params, &self.cached_czt);
        let _ = self.cached_subspace.set(subspace);
        Ok(spectrum)
    }

    /// Extracts a compact $N \times \min(P, N - P)$ orthonormal eigenvector basis
    /// from the running Hermitian covariance sum using [`engine_linalg::hermitian_eigen_jacobi`].
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn extract_compact_subspace(&self) -> Result<CompactSubspace, RadarError> {
        let n = self.samples_per_chirp;
        debug_assert!(n > 0 && self.snapshot_len > 0);
        debug_assert_eq!(self.covariance_sum.len(), n * n);

        let num_noise_vectors = n.saturating_sub(self.signal_subspace_dim);
        if num_noise_vectors == 0 {
            return Err(RadarError::InvalidSignalSubspace {
                samples: n,
                subspace: self.signal_subspace_dim,
            });
        }

        let inv_k = 1.0 / (self.snapshot_len as f64);
        let a_row_major: Vec<Complex<f64>> = self
            .covariance_sum
            .iter()
            .map(|&entry| entry * inv_k)
            .collect();
        let mut eigvals = vec![0.0_f64; n];
        let mut eigvecs = vec![Complex::new(0.0, 0.0); n * n];
        let mut scratch = vec![0.0_f64; hermitian_eigen_workspace_len(n)];
        let mut ws = LinalgWorkspace::new(&mut scratch);
        hermitian_eigen_jacobi(&a_row_major, n, &mut eigvals, &mut eigvecs, 50, &mut ws).map_err(
            |err| {
                let reason = match err {
                    LinalgError::InvalidInput => "Covariance matrix contains NaN or Inf",
                    _ => "Hermitian Jacobi eigensolver failed to converge",
                };
                RadarError::Math(math_commons::error::MathError::NumericalError { reason })
            },
        )?;

        // hermitian_eigen_jacobi sorts eigenvalues ascending: 0..num_noise_vectors is the noise
        // subspace, while num_noise_vectors..n is the signal subspace.
        let use_signal_complement = self.signal_subspace_dim < num_noise_vectors;
        let eig_range = if use_signal_complement {
            num_noise_vectors..n
        } else {
            0..num_noise_vectors
        };

        let mut basis_t =
            DenseMatrix::<Complex<f64>>::from_element(eig_range.len(), n, Complex::new(0.0, 0.0));
        for (col_idx, eig_idx) in eig_range.enumerate() {
            for r in 0..n {
                basis_t[(col_idx, r)] = eigvecs[mat_idx(r, eig_idx, n)];
            }
        }

        let mut autocorr = vec![Complex::new(0.0, 0.0); n];
        let autocorr_dc = compute_projection_autocorr(&basis_t, &mut autocorr);

        Ok(CompactSubspace {
            basis_t,
            autocorr_dc,
            autocorr,
            use_signal_complement,
        })
    }
}

/// Returns `true` when every complex sample has finite real and imaginary parts.
#[inline]
#[verified_engine::verified]
fn is_all_finite(samples: &[Complex<f64>]) -> bool {
    samples.iter().all(|z| z.re.is_finite() && z.im.is_finite())
}

/// Updates a row-major Hermitian $N \times N$ sum in place by `sign * (vec * vec^H)`.
#[verified_engine::verified]
fn accumulate_hermitian_outer(sum: &mut [Complex<f64>], vec: &[Complex<f64>], sign: f64) {
    let n = vec.len();
    let mut mat = MatrixViewMut::new(sum, n, n);
    for r in 0..n {
        let xr = vec[r] * sign;
        mat[RowCol::new(r, r)] += Complex::new(xr.re * vec[r].re + xr.im * vec[r].im, 0.0);
        for c in (r + 1)..n {
            let prod = xr * vec[c].conj();
            mat[RowCol::new(r, c)] += prod;
            mat[RowCol::new(c, r)] += prod.conj();
        }
    }
}

#[cfg(test)]
#[path = "super_resolution_tests.rs"]
mod tests;
