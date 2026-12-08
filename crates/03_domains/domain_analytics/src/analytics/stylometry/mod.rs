//! Quantitative stylometry: Burrows's Delta, Yule's $K$, Zipf-Mandelbrot fitting, and n-gram attribution.
// [cite:analytics]

/// Corpus z-score Burrows's Delta authorship attribution and distance metrics.
pub mod burrows_delta;
/// Lexical richness metrics: Yule's characteristic $K$, Type-Token Ratio, and Herdan's $C$.
pub mod lexical;
/// Preallocated character and word n-gram hashed feature extraction and attribution.
pub mod ngrams;
#[cfg(test)]
mod tests;
/// Zipf-Mandelbrot rank-frequency nonlinear regression via `engine_opt::fit::levenberg_marquardt`.
pub mod zipf;

pub use burrows_delta::{
    AttributionResult, BurrowsDeltaModel, attribute_burrows_delta_into, burrows_delta_distance,
    burrows_delta_workspace_bytes,
};
pub use lexical::{herdans_c, type_token_ratio, yules_k, yules_k_from_spectrum};
pub use ngrams::{
    attribute_text_ngrams_into, count_char_ngrams_into, count_word_ngrams_into,
    ngram_cosine_similarity,
};
pub use zipf::{ZipfMandelbrotFit, fit_pure_zipf, fit_zipf_mandelbrot};

use pure_math::theory_verification;

theory_verification!(
    module = "analytics",
    constants = {
        ZERO_SELF_DELTA = 0.0;
    },
    test = {
        use approx::assert_relative_eq;
        let z = [-1.0, 0.5, 1.5, -0.5];
        let d = crate::analytics::stylometry::burrows_delta_distance(&z, &z).expect("delta");
        assert_relative_eq!(d, ZERO_SELF_DELTA, epsilon = 1e-12);
    }
);
