// [cite:engine_spectral]
//! `#![no_std]` helper kernels for [`crate::analyzer2d::SpectralAnalyzer2D`].

use alloc::vec::Vec;

use crate::analyzer2d::{SpectralMode2D, SpectralPeak2D};
use crate::windows::hann_weight;

#[inline]
#[must_use]
#[verified_engine::verified]
pub(crate) const fn is_canonical_half_plane(
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    kx: isize,
    ky: isize,
) -> bool {
    ky > 0
        || ((ky == 0 || (h.is_multiple_of(2) && y == 0))
            && (kx >= 0 || (w.is_multiple_of(2) && x == 0)))
}

#[verified_engine::verified]
pub(crate) fn insert_sorted_peak(
    out: &mut [SpectralPeak2D],
    current_count: usize,
    candidate: SpectralPeak2D,
) -> usize {
    let cap = out.len();
    if current_count == cap && candidate.magnitude <= out[cap - 1].magnitude {
        return current_count;
    }
    let next_count = (current_count + 1).min(cap);
    let mut pos = current_count.min(cap - 1);
    while pos > 0 && candidate.magnitude > out[pos - 1].magnitude {
        out[pos] = out[pos - 1];
        pos -= 1;
    }
    out[pos] = candidate;
    debug_assert!(next_count <= cap);
    next_count
}

#[verified_engine::verified]
pub(crate) fn compute_finite_mean(field: &[f64]) -> f64 {
    if field.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    let mut count = 0_usize;
    for &v in field {
        if v.is_finite() {
            sum += v;
            count += 1;
        }
    }
    if count > 0 { sum / (count as f64) } else { 0.0 }
}

#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub(crate) fn build_hann_weights(n: usize) -> Vec<f64> {
    let mut weights = Vec::with_capacity(n);
    for i in 0..n {
        weights.push(hann_weight::<f64>(i, n));
    }
    debug_assert_eq!(weights.len(), n);
    weights
}

#[verified_engine::verified]
pub(crate) fn insert_ranked_mode(
    out: &mut [SpectralMode2D],
    count: &mut usize,
    candidate: SpectralMode2D,
) {
    let cap = out.len();
    if *count == cap && candidate.magnitude <= out[cap - 1].magnitude {
        return;
    }
    let mut pos = *count;
    while pos > 0 && candidate.magnitude > out[pos - 1].magnitude {
        if pos < cap {
            out[pos] = out[pos - 1];
        }
        pos -= 1;
    }
    if pos < cap {
        out[pos] = candidate;
        if *count < cap {
            *count += 1;
        }
    }
    debug_assert!(*count <= cap);
}

#[inline]
pub(crate) fn ensure_math(
    cond: bool,
    reason: &'static str,
) -> Result<(), math_commons::error::MathError> {
    if cond {
        Ok(())
    } else {
        Err(math_commons::error::MathError::NumericalError { reason })
    }
}

#[inline]
pub(crate) fn ensure_eq_math<A: PartialEq<B> + ?Sized, B: ?Sized>(
    left: &A,
    right: &B,
    reason: &'static str,
) -> Result<(), math_commons::error::MathError> {
    if left == right {
        Ok(())
    } else {
        Err(math_commons::error::MathError::NumericalError { reason })
    }
}
