//! Fourier Analysis and Transforms.
//!
//! This module provides continuous Fourier Analysis (Series and Transform via integration)
//! alongside foundational spectral transform traits.

pub mod continuous;
/// Submodule providing `traits` types, traits, and algorithms.
pub mod traits;

// Re-export continuous functions for backward compatibility.
pub use continuous::*;

// Re-export traits for convenience.
pub use traits::{SpectralTransform, TransformError};

// [cite:attention_is_all_you_need_rust]
