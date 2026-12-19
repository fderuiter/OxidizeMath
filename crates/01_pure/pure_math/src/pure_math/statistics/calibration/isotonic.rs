//! Monotonic Pool Adjacent Violators Algorithm (`PAVA`) isotonic regression with
//! piecewise-linear interpolation and zero-allocation scratch-slice kernels.

use math_commons::error::{MathError, MathResult};
use math_commons::math_kernel::types::Dimension;
use math_commons::primitives::UnitInterval;
use serde::{Deserialize, Serialize};

/// Contiguous pooled monotonic block produced by the Pool Adjacent Violators Algorithm (`PAVA`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PavaBlock {
    /// Minimum input score merged into this block.
    pub min_x: f64,
    /// Maximum input score merged into this block.
    pub max_x: f64,
    /// Pooled isotonic probability estimate $\hat{y}_b \in [0.0, 1.0]$.
    pub value: f64,
    /// Total positive sample weight accumulated in this block.
    pub weight: f64,
}

impl Default for PavaBlock {
    fn default() -> Self {
        Self {
            min_x: 0.0,
            max_x: 0.0,
            value: 0.0,
            weight: 0.0,
        }
    }
}

fn validate_pava_inputs(
    sorted_scores: &[f64],
    sorted_targets: &[f64],
    weights: Option<&[f64]>,
    blocks_scratch: &[PavaBlock],
) -> MathResult<()> {
    let n = sorted_scores.len();
    if n != sorted_targets.len() {
        return Err(MathError::DimensionMismatch {
            expected: Dimension(sorted_targets.len()),
            actual: Dimension(n),
        });
    }
    if let Some(w) = weights
        && w.len() != n
    {
        return Err(MathError::DimensionMismatch {
            expected: Dimension(n),
            actual: Dimension(w.len()),
        });
    }
    if n == 0 {
        return Err(MathError::NumericalError {
            reason: "PAVA isotonic regression requires at least one observation",
        });
    }
    if blocks_scratch.len() < n {
        return Err(MathError::DimensionMismatch {
            expected: Dimension(n),
            actual: Dimension(blocks_scratch.len()),
        });
    }
    Ok(())
}

fn validate_pava_obs(x: f64, y: f64, w: f64) -> MathResult<()> {
    if !x.is_finite() || !y.is_finite() || !(0.0..=1.0).contains(&y) || !w.is_finite() || w <= 0.0 {
        return Err(MathError::NumericalError {
            reason: "PAVA requires finite scores, targets in [0, 1], and positive weights",
        });
    }
    Ok(())
}

fn pool_pava_core(
    sorted_scores: &[f64],
    sorted_targets: &[f64],
    weights: Option<&[f64]>,
    blocks: &mut [PavaBlock],
) -> MathResult<usize> {
    let n = sorted_scores.len();
    let mut top = 0_usize;
    let mut i = 0_usize;
    while i < n {
        let x = sorted_scores[i];
        let y0 = sorted_targets[i];
        let w0 = weights.map_or(1.0, |ws| ws[i]);
        validate_pava_obs(x, y0, w0)?;
        if i > 0 && x < sorted_scores[i - 1] {
            return Err(MathError::NumericalError {
                reason: "fit_pava_sorted_into requires non-decreasing sorted_scores",
            });
        }
        let mut group_w = w0;
        let mut group_wy = w0 * y0;
        i += 1;
        while i < n {
            let xi = sorted_scores[i];
            if !xi.is_finite() {
                return Err(MathError::NumericalError {
                    reason: "PAVA requires finite scores, targets in [0, 1], and positive weights",
                });
            }
            if xi != x {
                break;
            }
            let yi = sorted_targets[i];
            let wi = weights.map_or(1.0, |ws| ws[i]);
            validate_pava_obs(xi, yi, wi)?;
            group_w += wi;
            group_wy += wi * yi;
            i += 1;
        }
        let block_x = if x == 0.0 { 0.0 } else { x };
        blocks[top] = PavaBlock {
            min_x: block_x,
            max_x: block_x,
            value: (group_wy / group_w).clamp(0.0, 1.0),
            weight: group_w,
        };
        top += 1;
        while top >= 2 && blocks[top - 2].value >= blocks[top - 1].value {
            let right = blocks[top - 1];
            let left = &mut blocks[top - 2];
            let total_w = left.weight + right.weight;
            left.value =
                ((left.weight * left.value + right.weight * right.value) / total_w).clamp(0.0, 1.0);
            left.weight = total_w;
            left.max_x = right.max_x;
            top -= 1;
        }
    }
    Ok(top)
}

/// Fits monotonic `PAVA` isotonic regression in $O(N)$ time into caller-allocated `blocks_scratch`
/// with zero heap allocations, returning the active block count `M <= sorted_scores.len()`.
#[verified_engine::verified]
pub fn fit_pava_sorted_into(
    sorted_scores: &[f64],
    sorted_targets: &[f64],
    weights: Option<&[f64]>,
    blocks_scratch: &mut [PavaBlock],
) -> MathResult<usize> {
    validate_pava_inputs(sorted_scores, sorted_targets, weights, blocks_scratch)?;
    pool_pava_core(sorted_scores, sorted_targets, weights, blocks_scratch)
}

/// Evaluates a fitted `PAVA` block slice at `score` using $O(\log M)$ binary search, constant
/// plateau values on pooled spans, piecewise-linear interpolation between blocks, and clamped tails.
#[verified_engine::verified]
pub fn predict_pava_blocks(blocks: &[PavaBlock], score: f64) -> MathResult<UnitInterval> {
    if blocks.is_empty() {
        return Err(MathError::NumericalError {
            reason: "Cannot predict with an empty PAVA block slice",
        });
    }
    if !score.is_finite() {
        return Err(MathError::NumericalError {
            reason: "Prediction score must be finite",
        });
    }
    let prob = if score <= blocks[0].min_x {
        blocks[0].value
    } else if score >= blocks[blocks.len() - 1].max_x {
        blocks[blocks.len() - 1].value
    } else {
        let pos = blocks.partition_point(|b| b.min_x <= score);
        let idx = pos - 1;
        let cur = blocks[idx];
        if score <= cur.max_x {
            cur.value
        } else {
            let next = blocks[idx + 1];
            let span = next.min_x - cur.max_x;
            if span <= f64::EPSILON {
                0.5 * (cur.value + next.value)
            } else {
                let t = ((score - cur.max_x) / span).clamp(0.0, 1.0);
                cur.value + t * (next.value - cur.value)
            }
        }
    };
    UnitInterval::new(prob.clamp(0.0, 1.0))
}

/// Non-parametric post-hoc isotonic probability calibrator solving the monotonic least-squares problem
/// $$\min_{\hat{y}_1 \le \dots \le \hat{y}_N} \sum_{i=1}^N w_i (y_i - \hat{y}_i)^2$$
/// via the $O(N)$ Pool Adjacent Violators Algorithm (`PAVA`) with piecewise-linear inter-block interpolation.
///
/// Reference: Ayer, Brunk, Ewing, Reid, & Silverman (1955), *Ann. Math. Statist.* 26(4),
/// DOI: 10.1214/aoms/1177728423; Zadrozny & Elkan (2002), *Proc. 8th ACM SIGKDD*,
/// DOI: 10.1145/775047.775151;
/// [`docs/math_specs/pure_math.md`](../../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Sorts arbitrary scores via `f64::total_cmp`, merges adjacent monotonicity violations in a single
/// linear stack pass, regularizes extreme block plateaus to $\[\epsilon_N, 1 - \epsilon_N\]$ with
/// $\epsilon_N = \min(0.25, 0.5 / (N + 1))$ to prevent unbounded log-loss spikes, and clamps all
/// interpolated predictions to $\[0, 1\]$.
///
/// # Domain of Validity
/// Requires non-empty matching `scores` and `outcomes` slices with finite scalar `scores` for
/// [`Self::fit`], and finite query scores for [`Self::predict`] and [`Self::predict_into`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IsotonicCalibrator {
    blocks: Vec<PavaBlock>,
}

impl IsotonicCalibrator {
    /// Fits an [`IsotonicCalibrator`] on arbitrary unsorted `(scores, outcomes)` pairs.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn fit(scores: &[f64], outcomes: &[bool]) -> MathResult<Self> {
        if scores.len() != outcomes.len() {
            return Err(MathError::DimensionMismatch {
                expected: Dimension(outcomes.len()),
                actual: Dimension(scores.len()),
            });
        }
        if scores.is_empty() {
            return Err(MathError::NumericalError {
                reason: "IsotonicCalibrator::fit requires non-empty inputs",
            });
        }
        let mut pairs: Vec<(f64, f64)> = scores
            .iter()
            .zip(outcomes.iter())
            .map(|(&s, &y)| (s, if y { 1.0 } else { 0.0 }))
            .collect();
        if pairs.iter().any(|(s, _)| !s.is_finite()) {
            return Err(MathError::NumericalError {
                reason: "IsotonicCalibrator::fit requires finite scores",
            });
        }
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

        let sorted_scores: Vec<f64> = pairs.iter().map(|(s, _)| *s).collect();
        let sorted_targets: Vec<f64> = pairs.iter().map(|(_, y)| *y).collect();
        let mut blocks = vec![PavaBlock::default(); pairs.len()];
        let count = fit_pava_sorted_into(&sorted_scores, &sorted_targets, None, &mut blocks)?;
        blocks.truncate(count);
        let tail_eps = (0.5 / ((pairs.len() + 1) as f64)).min(0.25);
        for block in &mut blocks {
            block.value = block.value.clamp(tail_eps, 1.0 - tail_eps);
        }
        Ok(Self { blocks })
    }

    /// Returns the fitted monotonic `PAVA` blocks.
    #[verified_engine::verified]
    pub fn blocks(&self) -> &[PavaBlock] {
        &self.blocks
    }

    /// Predicts a calibrated [`UnitInterval`] probability for a single scalar `score`.
    #[verified_engine::verified]
    pub fn predict(&self, score: f64) -> MathResult<UnitInterval> {
        predict_pava_blocks(&self.blocks, score)
    }

    /// Evaluates calibrated probabilities for `scores` into `out` with zero heap allocations.
    #[verified_engine::verified]
    pub fn predict_into(&self, scores: &[f64], out: &mut [UnitInterval]) -> MathResult<()> {
        if scores.len() != out.len() {
            return Err(MathError::DimensionMismatch {
                expected: Dimension(scores.len()),
                actual: Dimension(out.len()),
            });
        }
        for (s, dst) in scores.iter().zip(out.iter_mut()) {
            *dst = predict_pava_blocks(&self.blocks, *s)?;
        }
        Ok(())
    }
}
