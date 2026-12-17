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
use engine_spectral::{czt_workspace_bytes, try_czt};
use math_memory::OwnedByteArena;
use math_scalars::Complex;
use std::f64::consts::PI;
use std::sync::OnceLock;

/// Minimum range-sweep bin count above which Bluestein CZT fast convolution is used.
const DIRECT_SWEEP_MAX_BINS: usize = 16;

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
            return Ok(subspace.evaluate_range_sweep(&params));
        }

        let subspace = self.extract_compact_subspace()?;
        debug_assert!(subspace.basis_t.nrows() <= self.samples_per_chirp / 2);
        let spectrum = subspace.evaluate_range_sweep(&params);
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

        Ok(CompactSubspace {
            basis_t,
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

/// Compact transposed orthonormal eigenvector basis of shape $\min(P, N - P) \times N$
/// so each basis vector is stored contiguously as a row slice of length $N$.
struct CompactSubspace {
    basis_t: DenseMatrix<Complex<f64>>,
    use_signal_complement: bool,
}

/// Range sweep configuration for evaluating the MUSIC pseudospectrum.
struct RangeSweepParams {
    start_range: f64,
    end_range: f64,
    step_range: f64,
    bandwidth: f64,
    c: f64,
}

impl CompactSubspace {
    /// Evaluates $P(R) = (d(R) + 10^{-12})^{-1}$ across the uniform range grid.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn evaluate_range_sweep(&self, params: &RangeSweepParams) -> Vec<(f64, f64)> {
        let n = self.basis_t.ncols();
        debug_assert!(n > 0 && params.step_range > 0.0);

        let steps = ((params.end_range - params.start_range) / params.step_range).round() as usize;
        let num_bins = steps + 1;
        let constant_factor = (4.0 * PI * params.bandwidth) / (params.c * n as f64);

        if num_bins > DIRECT_SWEEP_MAX_BINS
            && constant_factor.is_finite()
            && params.start_range.is_finite()
            && params.step_range.is_finite()
            && let Some(spectrum) =
                self.evaluate_range_sweep_bluestein(params, num_bins, constant_factor)
        {
            return spectrum;
        }
        self.evaluate_range_sweep_direct(params, steps, constant_factor)
    }

    /// Evaluates a uniform range sweep via Bluestein CZT convolution in $O(r (N + K) \log(N + K))$.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn evaluate_range_sweep_bluestein(
        &self,
        params: &RangeSweepParams,
        num_bins: usize,
        constant_factor: f64,
    ) -> Option<Vec<(f64, f64)>> {
        let n = self.basis_t.ncols();
        let ws_bytes = czt_workspace_bytes::<f64>(n, num_bins);
        if ws_bytes == usize::MAX {
            return None;
        }
        let mut arena = OwnedByteArena::try_with_capacity(ws_bytes).ok()?;
        let (s0, c0) = (constant_factor * params.start_range).sin_cos();
        let (sd, cd) = (-(constant_factor * params.step_range)).sin_cos();
        let a_start = Complex::new(c0, s0);
        let w_step = Complex::new(cd, sd);

        let mut proj_norm_sq = vec![0.0_f64; num_bins];
        let mut col_czt = vec![Complex::new(0.0, 0.0); num_bins];
        for col_idx in 0..self.basis_t.nrows() {
            let col = self.basis_t.row_slice(col_idx)?;
            try_czt(col, a_start, w_step, &mut col_czt, &mut arena).ok()?;
            for (acc, val) in proj_norm_sq.iter_mut().zip(col_czt.iter()) {
                *acc += val.norm_sqr();
            }
        }

        let n_f64 = n as f64;
        let mut spectrum = Vec::with_capacity(num_bins);
        let mut r = params.start_range;
        for proj_sq in proj_norm_sq {
            let den = if self.use_signal_complement {
                (n_f64 - proj_sq).max(0.0)
            } else {
                proj_sq.max(0.0)
            };
            spectrum.push((r, 1.0 / (den + 1e-12)));
            r += params.step_range;
        }
        debug_assert_eq!(spectrum.len(), num_bins);
        Some(spectrum)
    }

    /// Direct phasor recurrence sweep retained for tiny grids ($\le 16$ bins) or fallback.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    fn evaluate_range_sweep_direct(
        &self,
        params: &RangeSweepParams,
        steps: usize,
        constant_factor: f64,
    ) -> Vec<(f64, f64)> {
        let n = self.basis_t.ncols();
        let n_f64 = n as f64;
        let mut spectrum = Vec::with_capacity(steps + 1);
        let mut a_vec = vec![Complex::new(0.0, 0.0); n];
        let mut r = params.start_range;

        for _ in 0..=steps {
            let (sin_alpha, cos_alpha) = (constant_factor * r).sin_cos();
            let step_phasor = Complex::new(cos_alpha, sin_alpha);
            a_vec[0] = Complex::new(1.0, 0.0);
            for k in 1..n {
                a_vec[k] = a_vec[k - 1] * step_phasor;
            }
            let mut proj_norm_sq = 0.0;
            for col_idx in 0..self.basis_t.nrows() {
                let Some(col) = self.basis_t.row_slice(col_idx) else {
                    continue;
                };
                let dot: Complex<f64> = col
                    .iter()
                    .zip(a_vec.iter())
                    .map(|(&c, &a)| c.conj() * a)
                    .sum();
                proj_norm_sq += dot.norm_sqr();
            }
            let den = if self.use_signal_complement {
                (n_f64 - proj_norm_sq).max(0.0)
            } else {
                proj_norm_sq.max(0.0)
            };
            spectrum.push((r, 1.0 / (den + 1e-12)));
            r += params.step_range;
        }
        debug_assert_eq!(spectrum.len(), steps + 1);
        spectrum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[verified_engine::verified]
    fn test_music_estimator_caches_and_invalidates_subspace() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<MusicEstimator>();

        let (n, m, p) = (16, 6, 2);
        let mut est = MusicEstimator::new(n, m, p).unwrap();
        let factor = (4.0 * PI * 4.0e9) / (3.0e8 * n as f64);
        for snap_idx in 0..m {
            let chirp: Vec<Complex<f64>> = (0..n)
                .map(|k| {
                    let ph1 = factor * 0.75 * k as f64 + 0.4 * snap_idx as f64;
                    let ph2 = factor * 1.45 * k as f64 + 0.9 * snap_idx as f64;
                    Complex::new(ph1.cos() + ph2.cos(), ph1.sin() + ph2.sin())
                })
                .collect();
            est.add_snapshot(&chirp).unwrap();
        }
        assert!(est.cached_subspace.get().is_none());

        let s1 = est.compute_spectrum(0.2, 2.0, 0.05, 4.0e9, 3.0e8).unwrap();
        let ptr1 = est.cached_subspace.get().unwrap() as *const CompactSubspace;
        let s2 = est.compute_spectrum(0.2, 2.0, 0.05, 4.0e9, 3.0e8).unwrap();
        let ptr2 = est.cached_subspace.get().unwrap() as *const CompactSubspace;
        assert_eq!(ptr1, ptr2);
        assert_eq!(s1, s2);

        let new_chirp: Vec<Complex<f64>> = (0..n)
            .map(|k| {
                let ph = factor * 1.10 * k as f64;
                Complex::new(ph.cos(), ph.sin())
            })
            .collect();
        est.add_snapshot(&new_chirp).unwrap();
        assert!(est.cached_subspace.get().is_none());
        let _ = est.compute_spectrum(0.2, 2.0, 0.05, 4.0e9, 3.0e8).unwrap();
        assert!(est.cached_subspace.get().is_some());
    }
}
