//! Lexical richness metrics: Yule's characteristic $K$, Type-Token Ratio, and Herdan's $C$.

use crate::error::StylometryError;

/// Computes Yule's characteristic $K$ lexical repeat-rate measure from per-type token counts.
///
/// $$K = 10^{4} \frac{M_2 - M_1}{M_1^2}, \qquad M_1 = \sum_{w} c_w = N, \quad M_2 = \sum_{w} c_w^2$$
///
/// Reference: Yule, G. U. (1944), *The Statistical Study of Literary Vocabulary*, Cambridge
/// University Press; Tweedie, F. J., & Baayen, R. H. (1998), DOI: `10.1023/A:1001749303137`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Accumulates $M_1$ and $M_2$ in `f64` with zero heap allocations; invariant to text length
/// under stationary multinomial sampling.
///
/// # Domain of Validity
/// Requires non-empty `type_counts` with positive total token count $M_1 > 0$.
///
/// # Example
///
/// ```rust
/// # use domain_analytics::__doctest_facade as oxidizemath;
/// use oxidizemath::analytics::stylometry::yules_k;
///
/// let k = yules_k(&[10, 5, 3, 2, 1, 1]).unwrap();
/// assert!(k > 0.0);
/// ```
#[verified_engine::verified]
pub fn yules_k(type_counts: &[u64]) -> Result<f64, StylometryError> {
    if type_counts.is_empty() {
        return Err(StylometryError::EmptyInput {
            reason: "type_counts must not be empty",
        });
    }
    let mut m1 = 0.0;
    let mut m2 = 0.0;
    for &c in type_counts {
        let cf = c as f64;
        m1 += cf;
        m2 += cf * cf;
    }
    if m1 <= 0.0 {
        return Err(StylometryError::EmptyInput {
            reason: "total token count must be > 0",
        });
    }
    Ok(10_000.0 * (m2 - m1) / (m1 * m1))
}

/// Computes Yule's characteristic $K$ directly from a frequency-of-frequencies spectrum `(r, V_r)`.
///
/// $$K = 10^{4} \frac{\sum_r r^2 V_r - N}{N^2}, \qquad N = \sum_r r V_r$$
///
/// Reference: Tweedie & Baayen (1998), DOI: `10.1023/A:1001749303137`;
/// [domain_analytics specification](../../../../../../docs/math_specs/domain_analytics.md).
///
/// # Stability
/// Zero-allocation scalar accumulation in `f64`.
///
/// # Domain of Validity
/// Requires non-empty spectrum with positive total tokens $N > 0$.
#[verified_engine::verified]
pub fn yules_k_from_spectrum(spectrum: &[(u64, u64)]) -> Result<f64, StylometryError> {
    if spectrum.is_empty() {
        return Err(StylometryError::EmptyInput {
            reason: "frequency spectrum must not be empty",
        });
    }
    let mut m1 = 0.0;
    let mut m2 = 0.0;
    for &(r, vr) in spectrum {
        let rf = r as f64;
        let vf = vr as f64;
        m1 += rf * vf;
        m2 += rf * rf * vf;
    }
    if m1 <= 0.0 {
        return Err(StylometryError::EmptyInput {
            reason: "total token count must be > 0",
        });
    }
    Ok(10_000.0 * (m2 - m1) / (m1 * m1))
}

/// Computes Type-Token Ratio $\text{TTR} = V / N$.
#[verified_engine::verified]
pub fn type_token_ratio(num_types: usize, num_tokens: usize) -> Result<f64, StylometryError> {
    if num_tokens == 0 {
        return Err(StylometryError::EmptyInput {
            reason: "num_tokens must be > 0",
        });
    }
    Ok((num_types as f64) / (num_tokens as f64))
}

/// Computes Herdan's logarithmic lexical diversity $C = \ln(V) / \ln(N)$.
#[verified_engine::verified]
pub fn herdans_c(num_types: usize, num_tokens: usize) -> Result<f64, StylometryError> {
    if num_types < 1 || num_tokens < 2 {
        return Err(StylometryError::EmptyInput {
            reason: "Herdan's C requires num_types >= 1 and num_tokens >= 2",
        });
    }
    Ok((num_types as f64).ln() / (num_tokens as f64).ln())
}
