//! Corpus z-score Burrows's Delta authorship attribution over `OwnedByteArena`.

use crate::error::StylometryError;
use math_memory::{OwnedByteArena, SolverWorkspace, padded_slice_bytes};

/// Nearest-author attribution result from Burrows's Delta.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttributionResult {
    /// Index of the closest candidate author profile.
    pub best_author: usize,
    /// Minimum Burrows's Delta distance $\Delta^*$.
    pub min_delta: f64,
    /// Runner-up distance (or `INFINITY` if only one candidate).
    pub runner_up_delta: f64,
}

/// Returns the `OwnedByteArena` capacity in bytes required by [`attribute_burrows_delta_into`].
#[verified_engine::verified]
pub fn burrows_delta_workspace_bytes(num_features: usize) -> usize {
    let f = num_features.max(1);
    3 * padded_slice_bytes::<f64>(f).unwrap_or(0) + 64
}

/// Evaluates Classic Burrows's Delta distance between two standardized z-score profiles:
/// $$\Delta(A, B) = \frac{1}{n} \sum_{i=1}^{n} |z_{A, i} - z_{B, i}|$$
///
/// Reference: Burrows, J. (2002), *'Delta': A Measure of Stylistic Difference and a Guide to
/// Likely Authorship*, *Literary and Linguistic Computing* 17(3), 267–287,
/// DOI: `10.1093/llc/17.3.267`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Evaluates the $\ell_1$ mean absolute z-score difference directly in `f64` with zero allocations.
///
/// # Domain of Validity
/// Requires non-empty equal-length finite z-score slices.
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::stylometry::burrows_delta_distance;
///
/// let d = burrows_delta_distance(&[1.0, -0.5, 0.2], &[0.5, -0.5, 0.7]).unwrap();
/// assert!((d - 1.0 / 3.0).abs() < 1e-12);
/// ```
#[verified_engine::verified]
pub fn burrows_delta_distance(z_a: &[f64], z_b: &[f64]) -> Result<f64, StylometryError> {
    if z_a.is_empty() {
        return Err(StylometryError::EmptyInput {
            reason: "z-score vectors must not be empty",
        });
    }
    if z_a.len() != z_b.len() {
        return Err(StylometryError::DimensionMismatch {
            expected: z_a.len(),
            actual: z_b.len(),
        });
    }
    let mut sum = 0.0;
    for (&a, &b) in z_a.iter().zip(z_b.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return Err(StylometryError::InvalidValue {
                name: "z_score",
                value: if !a.is_finite() { a } else { b },
            });
        }
        sum += (a - b).abs();
    }
    Ok(sum / (z_a.len() as f64))
}

/// Fitted corpus-standardized Burrows's Delta authorship model.
///
/// Standardizes raw word/feature frequencies $f_{d, i}$ using corpus mean $\mu_i$ and sample
/// standard deviation $\sigma_i$:
/// $$z_{d, i} = \frac{f_{d, i} - \mu_i}{\sigma_i}, \qquad \Delta(A, B) = \frac{1}{n}\sum_{i=1}^{n} |z_{A, i} - z_{B, i}|$$
///
/// Reference: Burrows, J. (2002), DOI: `10.1093/llc/17.3.267`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Features with zero corpus variance ($\sigma_i \le 10^{-15}$) are clamped to unit scale so
/// constant features contribute zero rather than `NaN`.
///
/// # Domain of Validity
/// Requires at least 2 corpus documents, `num_features >= 1`, and finite non-negative frequencies.
#[derive(Debug, Clone, PartialEq)]
pub struct BurrowsDeltaModel {
    num_features: usize,
    means: Vec<f64>,
    stds: Vec<f64>,
}

impl BurrowsDeltaModel {
    /// Fits corpus feature means and standard deviations from a row-major `num_docs x num_features` matrix.
    #[verified_engine::verified(alloc_ok = "batch_alloc")]
    pub fn fit(
        corpus_freqs: &[f64],
        num_docs: usize,
        num_features: usize,
    ) -> Result<Self, StylometryError> {
        if num_docs < 2 || num_features == 0 {
            return Err(StylometryError::EmptyInput {
                reason: "Burrows's Delta requires >= 2 documents and >= 1 feature",
            });
        }
        if corpus_freqs.len() != num_docs * num_features {
            return Err(StylometryError::DimensionMismatch {
                expected: num_docs * num_features,
                actual: corpus_freqs.len(),
            });
        }
        let mut means = vec![0.0; num_features];
        let mut stds = vec![0.0; num_features];
        compute_corpus_stats(corpus_freqs, num_docs, num_features, &mut means, &mut stds)?;
        Ok(Self {
            num_features,
            means,
            stds,
        })
    }

    /// Evaluates Burrows's Delta between two raw frequency profiles with zero heap allocations.
    #[verified_engine::verified]
    pub fn delta_raw(&self, profile_a: &[f64], profile_b: &[f64]) -> Result<f64, StylometryError> {
        if profile_a.len() != self.num_features || profile_b.len() != self.num_features {
            return Err(StylometryError::DimensionMismatch {
                expected: self.num_features,
                actual: profile_a.len().min(profile_b.len()),
            });
        }
        let mut sum = 0.0;
        for i in 0..self.num_features {
            let za = (profile_a[i] - self.means[i]) / self.stds[i];
            let zb = (profile_b[i] - self.means[i]) / self.stds[i];
            sum += (za - zb).abs();
        }
        Ok(sum / (self.num_features as f64))
    }
}

#[verified_engine::verified]
fn compute_corpus_stats(
    corpus_freqs: &[f64],
    num_docs: usize,
    num_features: usize,
    means: &mut [f64],
    stds: &mut [f64],
) -> Result<(), StylometryError> {
    let n = num_docs as f64;
    let denom = (num_docs - 1) as f64;
    for j in 0..num_features {
        let mut mean = 0.0;
        for d in 0..num_docs {
            let v = corpus_freqs[math_scalars::flatten_2d_index(j, d, num_features)];
            if !v.is_finite() {
                return Err(StylometryError::InvalidValue {
                    name: "frequency",
                    value: v,
                });
            }
            mean += v;
        }
        mean /= n;
        means[j] = mean;
        let mut ss = 0.0;
        for d in 0..num_docs {
            let diff = corpus_freqs[math_scalars::flatten_2d_index(j, d, num_features)] - mean;
            ss += diff * diff;
        }
        let sd = (ss / denom).sqrt();
        stds[j] = if sd > 1e-15 { sd } else { 1.0 };
    }
    Ok(())
}

/// Attributes a disputed document to the closest candidate author via Burrows's Delta
/// using `OwnedByteArena` scratch buffers with zero heap allocations.
///
/// Reference: Burrows, J. (2002), DOI: `10.1093/llc/17.3.267`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Computes corpus mean/SD and query z-scores inside `OwnedByteArena` with zero heap allocations.
///
/// # Domain of Validity
/// Requires `num_candidates >= 2`, `num_features >= 1`, `candidates.len() == num_candidates * num_features`,
/// `query.len() == num_features`, and `arena` sized by [`burrows_delta_workspace_bytes`].
#[verified_engine::verified]
pub fn attribute_burrows_delta_into(
    candidates: &[f64],
    num_candidates: usize,
    num_features: usize,
    query: &[f64],
    arena: &mut OwnedByteArena,
) -> Result<AttributionResult, StylometryError> {
    if num_candidates < 2 || num_features == 0 {
        return Err(StylometryError::EmptyInput {
            reason: "attribution requires >= 2 candidates and >= 1 feature",
        });
    }
    if candidates.len() != num_candidates * num_features {
        return Err(StylometryError::DimensionMismatch {
            expected: num_candidates * num_features,
            actual: candidates.len(),
        });
    }
    if query.len() != num_features {
        return Err(StylometryError::DimensionMismatch {
            expected: num_features,
            actual: query.len(),
        });
    }

    let mut cursor = arena.cursor();
    let means = cursor.alloc_slice::<f64>(num_features)?;
    let stds = cursor.alloc_slice::<f64>(num_features)?;
    let q_z = cursor.alloc_slice::<f64>(num_features)?;

    compute_corpus_stats(candidates, num_candidates, num_features, means, stds)?;
    for j in 0..num_features {
        if !query[j].is_finite() {
            return Err(StylometryError::InvalidValue {
                name: "query_frequency",
                value: query[j],
            });
        }
        q_z[j] = (query[j] - means[j]) / stds[j];
    }

    let mut best_author = 0usize;
    let mut min_delta = f64::INFINITY;
    let mut runner_up = f64::INFINITY;
    let inv_f = 1.0 / (num_features as f64);

    for c in 0..num_candidates {
        let mut acc = 0.0;
        let row = &candidates[c * num_features..(c + 1) * num_features];
        for j in 0..num_features {
            let cz = (row[j] - means[j]) / stds[j];
            acc += (cz - q_z[j]).abs();
        }
        let delta = acc * inv_f;
        if delta < min_delta {
            runner_up = min_delta;
            min_delta = delta;
            best_author = c;
        } else if delta < runner_up {
            runner_up = delta;
        }
    }

    Ok(AttributionResult {
        best_author,
        min_delta,
        runner_up_delta: runner_up,
    })
}
