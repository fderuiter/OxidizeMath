//! Compact subspace range-sweep evaluation (cached Bluestein autocorrelation CZT and direct fallback).

use engine_linalg::DenseMatrix;
use engine_spectral::CztPlan;
use math_memory::OwnedByteArena;
use math_scalars::Complex;
use std::f64::consts::PI;
use std::sync::Mutex;

/// Minimum range-sweep bin count above which Bluestein CZT fast convolution is used.
const DIRECT_SWEEP_MAX_BINS: usize = 16;

/// Precomputes the DC trace $c_0 = \sum_{j,p} |u_{j,p}|^2$ and fills the length-$N$ Hermitian
/// projection autocorrelation vector $\tilde{c}$ ($\tilde{c}_0 = 0$, $\tilde{c}_d = 2 \sum_j \sum_{p=d}^{N-1} u_{j,p} \overline{u_{j,p-d}}$)
/// in place so $c_0 + \operatorname{Re}(\sum_{d=1}^{N-1} \tilde{c}_d e^{-i\alpha d}) = \sum_j |u_j^H a(\alpha)|^2$.
#[verified_engine::verified]
pub(super) fn compute_projection_autocorr(
    basis_t: &DenseMatrix<Complex<f64>>,
    autocorr: &mut [Complex<f64>],
) -> f64 {
    let n = basis_t.ncols();
    debug_assert_eq!(autocorr.len(), n);
    autocorr.fill(Complex::new(0.0, 0.0));
    let mut c0 = 0.0_f64;
    for row_idx in 0..basis_t.nrows() {
        let Some(u) = basis_t.row_slice(row_idx) else {
            continue;
        };
        for &val in u {
            c0 += val.norm_sqr();
        }
        for lag in 1..n {
            let mut sum = Complex::new(0.0, 0.0);
            for p in lag..n {
                sum += u[p] * u[p - lag].conj();
            }
            autocorr[lag] += sum * 2.0;
        }
    }
    c0
}

/// Grid parameters uniquely identifying a cached Bluestein CZT plan.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct CztGridKey {
    pub(super) n: usize,
    pub(super) num_bins: usize,
    pub(super) a_start_bits: (u64, u64),
    pub(super) w_step_bits: (u64, u64),
}

/// Reusable Bluestein CZT plan and scratch buffers cached inside [`super::MusicEstimator`].
pub(super) struct CachedCztSweep {
    pub(super) key: CztGridKey,
    plan: CztPlan<f64>,
    arena: OwnedByteArena,
    pub(super) czt_out: Vec<Complex<f64>>,
}

/// Compact transposed orthonormal eigenvector basis of shape $\min(P, N - P) \times N$
/// plus its length-$N$ Hermitian projection autocorrelation vector.
pub(super) struct CompactSubspace {
    pub(super) basis_t: DenseMatrix<Complex<f64>>,
    pub(super) autocorr_dc: f64,
    pub(super) autocorr: Vec<Complex<f64>>,
    pub(super) use_signal_complement: bool,
}

/// Range sweep configuration for evaluating the MUSIC pseudospectrum.
pub(super) struct RangeSweepParams {
    pub(super) start_range: f64,
    pub(super) end_range: f64,
    pub(super) step_range: f64,
    pub(super) bandwidth: f64,
    pub(super) c: f64,
}

impl CompactSubspace {
    /// Evaluates $P(R) = (d(R) + 10^{-12})^{-1}$ across the uniform range grid.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub(super) fn evaluate_range_sweep(
        &self,
        params: &RangeSweepParams,
        cached_czt: &Mutex<Option<CachedCztSweep>>,
    ) -> Vec<(f64, f64)> {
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
                self.evaluate_range_sweep_bluestein(params, num_bins, constant_factor, cached_czt)
        {
            return spectrum;
        }
        self.evaluate_range_sweep_direct(params, steps, constant_factor)
    }

    /// Evaluates a uniform range sweep via a single cached Bluestein CZT over `autocorr`
    /// in $O((N + K) \log(N + K))$ with zero per-sweep scratch allocations after warmup.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub(super) fn evaluate_range_sweep_bluestein(
        &self,
        params: &RangeSweepParams,
        num_bins: usize,
        constant_factor: f64,
        cached_czt: &Mutex<Option<CachedCztSweep>>,
    ) -> Option<Vec<(f64, f64)>> {
        let n = self.autocorr.len();
        let (s0, c0) = (constant_factor * params.start_range).sin_cos();
        let (sd, cd) = (-(constant_factor * params.step_range)).sin_cos();
        let a_start = Complex::new(c0, s0);
        let w_step = Complex::new(cd, sd);
        let key = CztGridKey {
            n,
            num_bins,
            a_start_bits: (c0.to_bits(), s0.to_bits()),
            w_step_bits: (cd.to_bits(), sd.to_bits()),
        };

        let mut guard = cached_czt.lock().unwrap_or_else(|e| e.into_inner());
        let needs_rebuild = guard.as_ref().is_none_or(|c| c.key != key);
        if needs_rebuild {
            let plan = CztPlan::try_new(n, num_bins, a_start, w_step).ok()?;
            let ws_bytes = plan.workspace_bytes();
            if ws_bytes == usize::MAX {
                return None;
            }
            let arena = OwnedByteArena::try_with_capacity(ws_bytes).ok()?;
            let czt_out = vec![Complex::new(0.0, 0.0); num_bins];
            *guard = Some(CachedCztSweep {
                key,
                plan,
                arena,
                czt_out,
            });
        }
        let cache = guard.as_mut()?;
        cache
            .plan
            .execute(&self.autocorr, &mut cache.czt_out, &mut cache.arena)
            .ok()?;

        let n_f64 = n as f64;
        let mut spectrum = Vec::with_capacity(num_bins);
        let mut r = params.start_range;
        for val in &cache.czt_out {
            let proj_sq = self.autocorr_dc + val.re;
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
    pub(super) fn evaluate_range_sweep_direct(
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
