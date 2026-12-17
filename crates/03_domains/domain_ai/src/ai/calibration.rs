//! Supervised probabilistic calibration, proper scoring rules, and post-hoc recalibrators for AI models.
//!
//! Unlike [`crate::ai::self_calibration`]—which implements label-free LLM answer-clustering
//! self-consistency (`self_calibration_paper.tex`)—this module evaluates and recalibrates
//! probabilistic classifiers against ground-truth labels using verified primitives from
//! [`pure_math::pure_math::statistics::calibration`].
// [cite:supervised_calibration]
//!
//! ## Example
//!
//! ```rust
//! # use domain_ai::__doctest_facade as math_explorer;
//! use math_explorer::ai::calibration::{BinningStrategy, evaluate_binary_classifier};
//! use math_explorer::engine_linalg::DenseVector as DVector;
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let probs = DVector::from_vec(vec![0.1, 0.25, 0.75, 0.9]);
//!     let outcomes = [false, false, true, true];
//!     let report = evaluate_binary_classifier(&probs, &outcomes, 2, BinningStrategy::Uniform)?;
//!     assert!(report.roc_auc > 0.99);
//!     assert!(report.brier.brier_score < 0.05);
//!     Ok(())
//! }
//! ```

use bytemuck::{Pod, Zeroable};
use engine_linalg::{DenseMatrix as DMatrix, DenseVector as DVector};
use math_commons::error::MathError;
use math_commons::math_kernel::types::Dimension;
use math_commons::primitives::UnitInterval;
use math_memory::{ArenaLayout, ArenaRegion, OwnedByteArena};

use crate::error::AIError;

pub use pure_math::pure_math::statistics::calibration::{
    BinningStrategy, BrierDecomposition, CalibrationSummary, DEFAULT_LOG_LOSS_EPSILON,
    IsotonicCalibrator, PavaBlock, PlattConfig, PlattScaler, PrIntegration, PrPoint,
    ReliabilityBin, RocPoint, TemperatureScaler, binary_log_loss, brier_score, calibration_summary,
    dataset_gaussian_crps, ensemble_crps_sorted, expected_calibration_error, fit_pava_sorted_into,
    gaussian_crps, log_loss, maximum_calibration_error, multiclass_log_loss, murphy_decomposition,
    murphy_decomposition_binned, pr_auc, precision_recall_curve, predict_pava_blocks,
    reliability_curve, reliability_curve_uniform_into, roc_auc, roc_curve,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct ScoredOutcome {
    score: f64,
    outcome: u8,
    _pad: [u8; 7],
}

#[derive(Clone, Copy, Debug)]
struct CalibrationRegions {
    scored: ArenaRegion<ScoredOutcome>,
    bin_counts: ArenaRegion<usize>,
    bin_prob_sums: ArenaRegion<f64>,
    bin_pos_sums: ArenaRegion<f64>,
    row_major: ArenaRegion<f64>,
}

/// Pre-allocated [`OwnedByteArena`] workspace for zero-allocation supervised calibration kernels.
#[derive(Clone, Debug)]
pub struct CalibrationWorkspace {
    max_samples: usize,
    max_bins: usize,
    max_matrix_elems: usize,
    arena: OwnedByteArena,
    regions: CalibrationRegions,
}

impl CalibrationWorkspace {
    /// Pre-allocates sample, reliability-bin, and matrix scratch buffers in one [`OwnedByteArena`].
    #[must_use]
    pub fn new(max_samples: usize, max_bins: usize) -> Self {
        let matrix_cap = max_samples.saturating_mul(max_bins.max(1));
        Self::with_matrix_capacity(max_samples, max_bins, matrix_cap)
    }

    /// Fallibly pre-allocates buffers with an explicit `max_matrix_elems` capacity.
    ///
    /// # Errors
    /// Returns [`AIError::NumericalInvalid`] if the requested arena layout overflows `usize`.
    pub fn try_with_matrix_capacity(
        max_samples: usize,
        max_bins: usize,
        max_matrix_elems: usize,
    ) -> Result<Self, AIError> {
        let s_cap = max_samples.max(1);
        let b_cap = max_bins.max(1);
        let m_cap = max_matrix_elems.max(1);
        let mut layout = ArenaLayout::new();
        let err = |_| AIError::NumericalInvalid("CalibrationWorkspace arena layout overflow");
        let scored = layout.reserve::<ScoredOutcome>(s_cap).map_err(err)?;
        let bin_counts = layout.reserve::<usize>(b_cap).map_err(err)?;
        let bin_prob_sums = layout.reserve::<f64>(b_cap).map_err(err)?;
        let bin_pos_sums = layout.reserve::<f64>(b_cap).map_err(err)?;
        let row_major = layout.reserve::<f64>(m_cap).map_err(err)?;
        let arena = OwnedByteArena::from_layout(&layout);
        Ok(Self {
            max_samples: s_cap,
            max_bins: b_cap,
            max_matrix_elems: m_cap,
            arena,
            regions: CalibrationRegions {
                scored,
                bin_counts,
                bin_prob_sums,
                bin_pos_sums,
                row_major,
            },
        })
    }

    /// Pre-allocates buffers with an explicit `max_matrix_elems` capacity for multiclass logit flattening.
    #[must_use]
    pub fn with_matrix_capacity(
        max_samples: usize,
        max_bins: usize,
        max_matrix_elems: usize,
    ) -> Self {
        Self::try_with_matrix_capacity(max_samples, max_bins, max_matrix_elems)
            .expect("CalibrationWorkspace arena layout overflow")
    }

    /// Maximum binary sample count supported without reallocation.
    #[inline]
    #[must_use]
    pub const fn max_samples(&self) -> usize {
        self.max_samples
    }

    /// Maximum reliability bin count supported without reallocation.
    #[inline]
    #[must_use]
    pub const fn max_bins(&self) -> usize {
        self.max_bins
    }

    /// Maximum flattened logit matrix element count supported without reallocation.
    #[inline]
    #[must_use]
    pub const fn max_matrix_elems(&self) -> usize {
        self.max_matrix_elems
    }
}

/// Comprehensive supervised calibration and ranking report for a binary classifier.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BinaryClassifierCalibration {
    /// Exact Murphy decomposition (`brier_score`, `reliability`, `resolution`, `uncertainty`).
    pub brier: BrierDecomposition,
    /// Symmetrically clipped dataset binary log-loss.
    pub log_loss: f64,
    /// Sample-weighted Expected Calibration Error (`ECE`).
    pub ece: f64,
    /// Worst-bin Maximum Calibration Error (`MCE`).
    pub mce: f64,
    /// Receiver Operating Characteristic area under the curve (`ROC-AUC`).
    pub roc_auc: f64,
    /// Average-precision (`Step`) Precision-Recall area under the curve (`PR-AUC`).
    pub pr_auc: f64,
}

fn murphy_groups_sorted(sorted: &[ScoredOutcome], base_rate: f64) -> (f64, f64) {
    let n = sorted.len() as f64;
    let mut rel_sum = 0.0;
    let mut res_sum = 0.0;
    let mut idx = 0usize;
    while idx < sorted.len() {
        let p_k = sorted[idx].score;
        let bits = p_k.to_bits();
        let mut count = 0usize;
        let mut pos = 0usize;
        while idx < sorted.len() && sorted[idx].score.to_bits() == bits {
            count += 1;
            pos += usize::from(sorted[idx].outcome);
            idx += 1;
        }
        let n_k = count as f64;
        let o_bar = (pos as f64) / n_k;
        rel_sum += n_k * (p_k - o_bar) * (p_k - o_bar);
        res_sum += n_k * (o_bar - base_rate) * (o_bar - base_rate);
    }
    (rel_sum / n, res_sum / n)
}

fn ece_mce_sorted(
    sorted: &[ScoredOutcome],
    num_bins: usize,
    strategy: BinningStrategy,
    bin_counts: &mut [usize],
    bin_prob_sums: &mut [f64],
    bin_pos_sums: &mut [f64],
) -> (f64, f64) {
    let n = sorted.len();
    let inv_n = 1.0 / (n as f64);
    let mut ece = 0.0;
    let mut mce = 0.0_f64;
    match strategy {
        BinningStrategy::Uniform => {
            bin_counts[..num_bins].fill(0);
            bin_prob_sums[..num_bins].fill(0.0);
            bin_pos_sums[..num_bins].fill(0.0);
            for item in sorted {
                let b = ((item.score * (num_bins as f64)).floor() as usize).min(num_bins - 1);
                bin_counts[b] += 1;
                bin_prob_sums[b] += item.score;
                bin_pos_sums[b] += f64::from(item.outcome);
            }
            for b in 0..num_bins {
                if bin_counts[b] > 0 {
                    let c = bin_counts[b] as f64;
                    let gap = (bin_prob_sums[b] / c - bin_pos_sums[b] / c).abs();
                    ece += (c * inv_n) * gap;
                    mce = mce.max(gap);
                }
            }
        }
        BinningStrategy::Quantile => {
            for b in 0..num_bins {
                let start = (b * n) / num_bins;
                let end = ((b + 1) * n) / num_bins;
                if start >= end {
                    continue;
                }
                let slice = &sorted[start..end];
                let c = slice.len() as f64;
                let mean_p = slice.iter().map(|s| s.score).sum::<f64>() / c;
                let mean_y = slice.iter().map(|s| f64::from(s.outcome)).sum::<f64>() / c;
                let gap = (mean_p - mean_y).abs();
                ece += (c * inv_n) * gap;
                mce = mce.max(gap);
            }
        }
    }
    (ece, mce)
}

fn roc_pr_auc_from_ascending(
    sorted: &[ScoredOutcome],
    n_pos: usize,
    n_neg: usize,
) -> Result<(f64, f64), AIError> {
    if n_pos == 0 || n_neg == 0 {
        return Err(AIError::NumericalInvalid(
            "ROC/PR AUC requires both positive and negative outcomes",
        ));
    }
    let inv_pos = 1.0 / (n_pos as f64);
    let inv_neg = 1.0 / (n_neg as f64);
    let (mut prev_fpr, mut prev_tpr, mut prev_rec) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut roc_area, mut pr_area) = (0.0_f64, 0.0_f64);
    let (mut tp, mut fp) = (0usize, 0usize);
    let mut idx = sorted.len();
    while idx > 0 {
        let bits = sorted[idx - 1].score.to_bits();
        while idx > 0 && sorted[idx - 1].score.to_bits() == bits {
            idx -= 1;
            if sorted[idx].outcome != 0 {
                tp += 1;
            } else {
                fp += 1;
            }
        }
        let fpr = (fp as f64) * inv_neg;
        let tpr = (tp as f64) * inv_pos;
        let prec = (tp as f64) / ((tp + fp) as f64);
        roc_area += 0.5 * (fpr - prev_fpr) * (tpr + prev_tpr);
        pr_area += (tpr - prev_rec) * prec;
        prev_fpr = fpr;
        prev_tpr = tpr;
        prev_rec = tpr;
    }
    Ok((roc_area.clamp(0.0, 1.0), pr_area.clamp(0.0, 1.0)))
}

/// Evaluates proper scoring rules, calibration errors, and ranking AUCs with zero heap allocations.
///
/// # Errors
/// Returns [`AIError`] when inputs are empty, mismatched, out of `[0, 1]`, lack both classes,
/// or exceed `ws` capacities.
#[verified_engine::verified]
pub fn evaluate_binary_classifier_into(
    predicted_probs: &[f64],
    outcomes: &[bool],
    num_bins: usize,
    strategy: BinningStrategy,
    ws: &mut CalibrationWorkspace,
) -> Result<BinaryClassifierCalibration, AIError> {
    let n = predicted_probs.len();
    if n != outcomes.len() {
        return Err(AIError::Math(MathError::DimensionMismatch {
            expected: Dimension(outcomes.len()),
            actual: Dimension(n),
        }));
    }
    if n == 0 || num_bins == 0 {
        return Err(AIError::NumericalInvalid(
            "evaluate_binary_classifier_into requires non-empty samples and positive num_bins",
        ));
    }
    if n > ws.max_samples || num_bins > ws.max_bins {
        return Err(AIError::Math(MathError::DimensionMismatch {
            expected: Dimension(ws.max_samples.min(ws.max_bins)),
            actual: Dimension(n.max(num_bins)),
        }));
    }
    let regs = ws.regions;
    let mut cursor = ws.arena.raw_cursor();
    let scored = &mut cursor.region_mut(regs.scored)[..n];
    let bin_counts = cursor.region_mut(regs.bin_counts);
    let bin_prob_sums = cursor.region_mut(regs.bin_prob_sums);
    let bin_pos_sums = cursor.region_mut(regs.bin_pos_sums);

    let eps = DEFAULT_LOG_LOSS_EPSILON;
    let upper = 1.0 - eps;
    let (mut sq_err, mut ll_sum) = (0.0_f64, 0.0_f64);
    let mut n_pos = 0usize;
    for (slot, (&p, &y)) in scored
        .iter_mut()
        .zip(predicted_probs.iter().zip(outcomes.iter()))
    {
        let u = UnitInterval::new(p)?;
        let y_f = if y { 1.0 } else { 0.0 };
        let diff = u.value() - y_f;
        sq_err += diff * diff;
        let p_c = u.value().clamp(eps, upper);
        let q_c = u.complement().clamp(eps, upper);
        ll_sum -= if y { p_c.ln() } else { q_c.ln() };
        n_pos += usize::from(y);
        *slot = ScoredOutcome {
            score: u.value(),
            outcome: u8::from(y),
            _pad: [0; 7],
        };
    }
    scored.sort_unstable_by(|a, b| a.score.total_cmp(&b.score));
    let n_f = n as f64;
    let base_rate = (n_pos as f64) / n_f;
    let (reliability, resolution) = murphy_groups_sorted(scored, base_rate);
    let (ece, mce) = ece_mce_sorted(
        scored,
        num_bins,
        strategy,
        bin_counts,
        bin_prob_sums,
        bin_pos_sums,
    );
    let (roc, pr) = roc_pr_auc_from_ascending(scored, n_pos, n - n_pos)?;
    Ok(BinaryClassifierCalibration {
        brier: BrierDecomposition {
            brier_score: sq_err / n_f,
            reliability,
            resolution,
            uncertainty: base_rate * (1.0 - base_rate),
        },
        log_loss: ll_sum / n_f,
        ece,
        mce,
        roc_auc: roc,
        pr_auc: pr,
    })
}

/// Evaluates proper scoring rules, calibration errors, and threshold ranking AUCs for a
/// `DVector<f64>` of predicted positive-class probabilities.
pub fn evaluate_binary_classifier(
    predicted_probs: &DVector<f64>,
    outcomes: &[bool],
    num_bins: usize,
    strategy: BinningStrategy,
) -> Result<BinaryClassifierCalibration, AIError> {
    let mut ws = CalibrationWorkspace::new(predicted_probs.len().max(1), num_bins.max(1));
    evaluate_binary_classifier_into(
        predicted_probs.as_slice(),
        outcomes,
        num_bins,
        strategy,
        &mut ws,
    )
}

/// Applies a fitted [`PlattScaler`] to `eval_logits` into `out_probs` with zero heap allocations.
///
/// # Errors
/// Returns [`AIError`] when slice lengths differ or any logit is non-finite.
#[verified_engine::verified]
pub fn apply_platt_into(
    scaler: &PlattScaler,
    eval_logits: &[f64],
    out_probs: &mut [f64],
) -> Result<(), AIError> {
    if eval_logits.len() != out_probs.len() {
        return Err(AIError::Math(MathError::DimensionMismatch {
            expected: Dimension(eval_logits.len()),
            actual: Dimension(out_probs.len()),
        }));
    }
    for (dst, &z) in out_probs.iter_mut().zip(eval_logits.iter()) {
        *dst = scaler.predict_proba(z)?.value();
    }
    Ok(())
}

/// Fits a [`PlattScaler`] on a `DVector<f64>` of held-out classifier logits and returns calibrated probabilities.
pub fn fit_and_apply_platt(
    cal_logits: &DVector<f64>,
    cal_outcomes: &[bool],
    eval_logits: &DVector<f64>,
) -> Result<(PlattScaler, DVector<f64>), AIError> {
    let scaler = PlattScaler::fit(cal_logits.as_slice(), cal_outcomes)?;
    let mut calibrated = vec![0.0_f64; eval_logits.len()];
    apply_platt_into(&scaler, eval_logits.as_slice(), &mut calibrated)?;
    Ok((scaler, DVector::from_vec(calibrated)))
}

/// Fits a multiclass [`TemperatureScaler`] on a `(n_samples, n_classes)` logit matrix using
/// pre-allocated [`CalibrationWorkspace`] scratch storage with zero heap allocations.
///
/// # Errors
/// Returns [`AIError`] when matrix dimensions overflow, exceed `ws.max_matrix_elems()`,
/// or fail multiclass temperature fitting.
#[verified_engine::verified]
pub fn fit_temperature_matrix_into(
    logits: &DMatrix<f64>,
    targets: &[usize],
    ws: &mut CalibrationWorkspace,
) -> Result<TemperatureScaler, AIError> {
    let total = logits.nrows().checked_mul(logits.ncols()).ok_or_else(|| {
        AIError::Math(MathError::DimensionMismatch {
            expected: Dimension(logits.nrows()),
            actual: Dimension(logits.ncols()),
        })
    })?;
    if total > ws.max_matrix_elems {
        return Err(AIError::Math(MathError::DimensionMismatch {
            expected: Dimension(ws.max_matrix_elems),
            actual: Dimension(total),
        }));
    }
    let row_major = &mut ws.arena.region_slice_mut(ws.regions.row_major)[..total];
    let ncols = logits.ncols();
    for r in 0..logits.nrows() {
        let base = r * ncols;
        for c in 0..ncols {
            row_major[base + c] = logits[(r, c)];
        }
    }
    Ok(TemperatureScaler::fit_multiclass(
        row_major, ncols, targets,
    )?)
}

/// Fits a multiclass [`TemperatureScaler`] on a `(n_samples, n_classes)` logit matrix.
pub fn fit_temperature_matrix(
    logits: &DMatrix<f64>,
    targets: &[usize],
) -> Result<TemperatureScaler, AIError> {
    let total = logits.nrows().checked_mul(logits.ncols()).ok_or_else(|| {
        AIError::Math(MathError::DimensionMismatch {
            expected: Dimension(logits.nrows()),
            actual: Dimension(logits.ncols()),
        })
    })?;
    let mut ws = CalibrationWorkspace::with_matrix_capacity(1, 1, total.max(1));
    fit_temperature_matrix_into(logits, targets, &mut ws)
}

// [cite:supervised_calibration]

#[cfg(test)]
#[path = "calibration_tests.rs"]
mod tests;
