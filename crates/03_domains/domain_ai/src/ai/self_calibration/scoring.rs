use super::types::Response;
use crate::error::AIError;
use math_commons::error::MathError;
use math_commons::math_kernel::types::Dimension;
use math_memory::{ArenaLayout, ArenaRegion, OwnedByteArena};

#[derive(Clone, Copy, Debug)]
struct SelfCalibrationRegions {
    scores: ArenaRegion<f64>,
    target_dist: ArenaRegion<f64>,
}

/// Pre-allocated [`OwnedByteArena`] workspace for zero-allocation LLM self-calibration kernels.
#[derive(Clone, Debug)]
pub struct SelfCalibrationWorkspace {
    capacity: usize,
    arena: OwnedByteArena,
    regions: SelfCalibrationRegions,
}

impl SelfCalibrationWorkspace {
    /// Fallibly pre-allocates score and target-distribution buffers for up to `capacity` responses.
    ///
    /// # Errors
    /// Returns [`AIError::NumericalInvalid`] if the requested arena layout overflows `usize`.
    pub fn try_new(capacity: usize) -> Result<Self, AIError> {
        let cap = capacity.max(1);
        let mut layout = ArenaLayout::new();
        let err = |_| AIError::NumericalInvalid("SelfCalibrationWorkspace arena layout overflow");
        let scores = layout.reserve::<f64>(cap).map_err(err)?;
        let target_dist = layout.reserve::<f64>(cap).map_err(err)?;
        let arena = OwnedByteArena::from_layout(&layout);
        Ok(Self {
            capacity: cap,
            arena,
            regions: SelfCalibrationRegions {
                scores,
                target_dist,
            },
        })
    }

    /// Pre-allocates score and target-distribution buffers for up to `capacity` responses.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self::try_new(capacity).expect("SelfCalibrationWorkspace arena layout overflow")
    }

    /// Maximum response count supported without reallocation.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Immutable view of the pre-allocated soft self-consistency score buffer.
    #[inline]
    #[must_use]
    pub fn scores(&self) -> &[f64] {
        self.arena.region_slice(self.regions.scores)
    }

    /// Immutable view of the pre-allocated target probability distribution buffer.
    #[inline]
    #[must_use]
    pub fn target_dist(&self) -> &[f64] {
        self.arena.region_slice(self.regions.target_dist)
    }

    #[inline]
    pub(super) fn split_buffers_mut(&mut self) -> (&mut [f64], &mut [f64]) {
        let regs = self.regions;
        let mut cursor = self.arena.raw_cursor();
        let scores = cursor.region_mut(regs.scores);
        let target_dist = cursor.region_mut(regs.target_dist);
        (scores, target_dist)
    }
}

/// Calculates soft self-consistency scores into `out_scores` with zero heap allocations.
///
/// # Errors
/// Returns `AIError::Math(MathError::DimensionMismatch { .. })` when `out_scores.len() < responses.len()`.
#[verified_engine::verified]
pub fn calculate_soft_self_consistency_scores_into(
    responses: &[Response],
    out_scores: &mut [f64],
) -> Result<(), AIError> {
    let n = responses.len();
    if out_scores.len() < n {
        return Err(AIError::Math(MathError::DimensionMismatch {
            expected: Dimension(n),
            actual: Dimension(out_scores.len()),
        }));
    }
    let out = &mut out_scores[..n];
    if n == 0 {
        return Ok(());
    }
    let mut total_prob = 0.0_f64;
    for r in responses {
        if !r.probability.is_finite() || r.probability < 0.0 {
            out.fill(0.0);
            return Ok(());
        }
        total_prob += r.probability;
    }
    if !total_prob.is_finite() || total_prob <= 0.0 {
        out.fill(0.0);
        return Ok(());
    }
    let inv_total = 1.0 / total_prob;
    for (slot, resp) in out.iter_mut().zip(responses.iter()) {
        let mut cluster_sum = 0.0_f64;
        for other in responses {
            if other.answer == resp.answer {
                cluster_sum += other.probability;
            }
        }
        *slot = (cluster_sum * inv_total).clamp(0.0, 1.0);
    }
    Ok(())
}

/// Calculates the soft self-consistency scores for a set of responses.
///
/// # Arguments
///
/// * `responses` - A slice of responses.
///
/// # Returns
///
/// A vector of scores corresponding to each response.
pub fn calculate_soft_self_consistency_scores(responses: &[Response]) -> Vec<f64> {
    let mut scores = vec![0.0_f64; responses.len()];
    let _ = calculate_soft_self_consistency_scores_into(responses, &mut scores);
    scores
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::self_calibration::types::Response;
    use verified_engine::engine::VerifiedEngine;

    #[test]
    #[verified_engine::verified]
    fn test_calculate_soft_self_consistency_scores() {
        let responses = vec![
            Response {
                text: "A".to_string(),
                probability: 0.8,
                answer: "A".to_string(),
            },
            Response {
                text: "B".to_string(),
                probability: 0.1,
                answer: "B".to_string(),
            },
            Response {
                text: "A".to_string(),
                probability: 0.05,
                answer: "A".to_string(),
            },
            Response {
                text: "B".to_string(),
                probability: 0.05,
                answer: "B".to_string(),
            },
        ];
        let scores = calculate_soft_self_consistency_scores(&responses);
        let expected_scores = [0.85, 0.15, 0.85, 0.15];
        assert_eq!(scores.len(), expected_scores.len());
        for (score, expected) in scores.iter().zip(expected_scores.iter()) {
            assert!((score - expected).abs() < math_commons::registry::TOLERANCE_STANDARD);
        }

        let mut ws = SelfCalibrationWorkspace::new(responses.len());
        let _guard = crate::VERIFIED_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (_, metrics) = VerifiedEngine::run_verified(|| {
            let (score_buf, _) = ws.split_buffers_mut();
            calculate_soft_self_consistency_scores_into(&responses, score_buf)
                .expect("zero-alloc scores");
        });
        assert_eq!(metrics.heap_allocations, 0);
        for (&score, &expected) in ws.scores().iter().zip(expected_scores.iter()) {
            assert!((score - expected).abs() < math_commons::registry::TOLERANCE_STANDARD);
        }

        // Duplicate unnormalized answer clusters must be normalized and bounded to [0.0, 1.0].
        let duplicate_cluster = vec![
            Response {
                text: "chain 1".to_string(),
                probability: 0.85,
                answer: "42".to_string(),
            },
            Response {
                text: "chain 2".to_string(),
                probability: 0.90,
                answer: "42".to_string(),
            },
        ];
        let dup_scores = calculate_soft_self_consistency_scores(&duplicate_cluster);
        assert_eq!(dup_scores, vec![1.0, 1.0]);
    }
}
