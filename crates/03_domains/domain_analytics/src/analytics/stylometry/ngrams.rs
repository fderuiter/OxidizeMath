//! Preallocated character and word n-gram hashed feature extraction and authorship attribution.

use crate::error::StylometryError;
use math_memory::{OwnedByteArena, SolverWorkspace};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
#[verified_engine::verified]
fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut hash = FNV_OFFSET;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Counts normalized byte/character n-gram frequencies into a preallocated `buckets` slice
/// using FNV-1a feature hashing with zero heap allocations.
///
/// For $N$-gram order $n \ge 1$ and $B$ hash buckets, writes $p_b = c_b / \sum_k c_k$ into `buckets`.
///
/// Reference: Stamatatos, E. (2009), *A Survey of Modern Authorship Attribution Methods*,
/// *JASIST* 60(3), 538–556, DOI: `10.1002/asi.21001`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Zero heap allocations; deterministic across platforms via 64-bit FNV-1a hashing.
///
/// # Domain of Validity
/// Requires `n >= 1`, `buckets.len() >= 2`, and `text.len() >= n`.
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::stylometry::count_char_ngrams_into;
///
/// let mut hist = [0.0_f64; 32];
/// count_char_ngrams_into("to be or not to be", 3, &mut hist).unwrap();
/// let sum: f64 = hist.iter().sum();
/// assert!((sum - 1.0).abs() < 1e-12);
/// ```
#[verified_engine::verified]
pub fn count_char_ngrams_into(
    text: &str,
    n: usize,
    buckets: &mut [f64],
) -> Result<usize, StylometryError> {
    if n == 0 {
        return Err(StylometryError::InvalidNgramConfig {
            reason: "character n-gram order n must be >= 1",
        });
    }
    if buckets.len() < 2 {
        return Err(StylometryError::InvalidNgramConfig {
            reason: "bucket slice must have length >= 2",
        });
    }
    let bytes = text.as_bytes();
    if bytes.len() < n {
        return Err(StylometryError::EmptyInput {
            reason: "text shorter than character n-gram order",
        });
    }
    buckets.fill(0.0);
    let total = bytes.len() - n + 1;
    let m = buckets.len();
    for start in 0..total {
        let h = fnv1a_bytes(&bytes[start..start + n]);
        let idx = (h as usize) % m;
        buckets[idx] += 1.0;
    }
    let inv = 1.0 / (total as f64);
    for b in buckets.iter_mut() {
        *b *= inv;
    }
    Ok(total)
}

/// Counts normalized whitespace-delimited word n-gram frequencies into a preallocated `buckets` slice
/// with zero heap allocations.
///
/// Reference: Stamatatos (2009), DOI: `10.1002/asi.21001`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Uses a fixed sliding ring of word hashes (`n <= 8`) with zero heap allocations.
///
/// # Domain of Validity
/// Requires `1 <= n <= 8`, `buckets.len() >= 2`, and at least `n` whitespace-separated tokens.
#[verified_engine::verified]
pub fn count_word_ngrams_into(
    text: &str,
    n: usize,
    buckets: &mut [f64],
) -> Result<usize, StylometryError> {
    if n == 0 || n > 8 {
        return Err(StylometryError::InvalidNgramConfig {
            reason: "word n-gram order must be in 1..=8",
        });
    }
    if buckets.len() < 2 {
        return Err(StylometryError::InvalidNgramConfig {
            reason: "bucket slice must have length >= 2",
        });
    }
    buckets.fill(0.0);
    let mut ring = [0_u64; 8];
    let mut seen = 0usize;
    let mut total = 0usize;
    let m = buckets.len();

    for word in text.split_whitespace() {
        let wh = fnv1a_bytes(word.as_bytes());
        ring[seen % n] = wh;
        seen += 1;
        if seen >= n {
            let mut combined = FNV_OFFSET;
            for offset in 0..n {
                let slot = (seen - n + offset) % n;
                combined ^= ring[slot];
                combined = combined.wrapping_mul(FNV_PRIME);
            }
            buckets[(combined as usize) % m] += 1.0;
            total += 1;
        }
    }
    if total == 0 {
        return Err(StylometryError::EmptyInput {
            reason: "text contains fewer words than n-gram order",
        });
    }
    let inv = 1.0 / (total as f64);
    for b in buckets.iter_mut() {
        *b *= inv;
    }
    Ok(total)
}

/// Evaluates cosine similarity $\frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \|\mathbf{b}\|_2}$
/// between two n-gram feature vectors with zero heap allocations.
#[verified_engine::verified]
pub fn ngram_cosine_similarity(a: &[f64], b: &[f64]) -> Result<f64, StylometryError> {
    if a.is_empty() {
        return Err(StylometryError::EmptyInput {
            reason: "feature vectors must not be empty",
        });
    }
    if a.len() != b.len() {
        return Err(StylometryError::DimensionMismatch {
            expected: a.len(),
            actual: b.len(),
        });
    }
    let mut dot = 0.0;
    let mut na = 0.0;
    let mut nb = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-30 {
        return Ok(0.0);
    }
    Ok((dot / denom).clamp(-1.0, 1.0))
}

/// Attributes a query text to the most similar reference text via character n-gram cosine similarity
/// using `OwnedByteArena` scratch buffers with zero heap allocations.
///
/// Reference: Stamatatos (2009), DOI: `10.1002/asi.21001`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Reuses two fixed bucket vectors inside `OwnedByteArena` with zero heap allocations.
///
/// # Domain of Validity
/// Requires non-empty `candidates`, `n >= 1`, and `num_buckets >= 4`.
#[verified_engine::verified]
pub fn attribute_text_ngrams_into(
    candidates: &[&str],
    query: &str,
    n: usize,
    num_buckets: usize,
    arena: &mut OwnedByteArena,
) -> Result<(usize, f64), StylometryError> {
    if candidates.is_empty() {
        return Err(StylometryError::EmptyInput {
            reason: "candidates must not be empty",
        });
    }
    let mut cursor = arena.cursor();
    let q_buf = cursor.alloc_slice::<f64>(num_buckets)?;
    let c_buf = cursor.alloc_slice::<f64>(num_buckets)?;
    count_char_ngrams_into(query, n, q_buf)?;
    let mut best_idx = 0usize;
    let mut best_sim = f64::NEG_INFINITY;
    for (idx, &cand) in candidates.iter().enumerate() {
        count_char_ngrams_into(cand, n, c_buf)?;
        let sim = ngram_cosine_similarity(q_buf, c_buf)?;
        if sim > best_sim {
            best_sim = sim;
            best_idx = idx;
        }
    }
    Ok((best_idx, best_sim))
}
