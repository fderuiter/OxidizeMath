//! Mathematical music theory: prime-limit tuning lattices, neo-Riemannian
//! Tonnetz operators, Bjorklund Euclidean rhythms, and Plomp-Levelt sensory
//! roughness.
//!
//! # Mathematical Formulation
//!
//! 1. **Prime-limit just intonation**: Positive rational frequency ratios
//!    $r = p / q \in \mathbb{Q}_{>0}$ are mapped to cents via
//!    $c(r) = 1200 \log_2(p / q)$. The Pythagorean comma is
//!    $(3/2)^{12} / 2^7 = 3^{12} / 2^{19} \approx +23.46001\text{ cents}$ and
//!    the syntonic comma is $(3/2)^4 / (2^2 \cdot 5) = 81 / 80 \approx +21.50629\text{ cents}$.
//! 2. **Neo-Riemannian Tonnetz**: Major and minor triads $(r, m) \in \mathbb{Z}_{12} \times \{M, m\}$
//!    transform under the involutions $P$ (parallel), $L$ (leading-tone exchange),
//!    and $R$ (relative), each moving a single pitch class by at most two semitones.
//! 3. **Euclidean rhythms**: Bjorklund's algorithm distributes $k$ pulses across
//!    $n$ steps as evenly as possible using Euclid's greatest-common-divisor
//!    recurrence.
//! 4. **Plomp-Levelt roughness**: Pairs of sinusoids at frequencies $(f_1, f_2)$
//!    with amplitudes $(a_1, a_2)$ contribute sensory dissonance
//!    $R = \min(a_1, a_2)\,\bigl(e^{-b_1 s \Delta f} - e^{-b_2 s \Delta f}\bigr)$
//!    using Sethares's critical-bandwidth parameterization.
//!
//! # Complexity & Allocation
//!
//! - Rational arithmetic, Tonnetz operators, and Plomp-Levelt pair evaluation
//!   run in $O(1)$ time with zero heap allocations.
//! - Bjorklund rhythm generation runs in $O(n^2)$ worst-case time using caller
//!   [`oxidize_core::arena::OwnedByteArena`] scratch storage and zero heap allocations.
//! - Spectrum roughness runs in $O(m^2)$ time over $m$ partials with zero heap
//!   allocations.
//!
//! # References
//!
//! - Cohn, R. (1998). *Introduction to Neo-Riemannian Theory: A Survey and a
//!   Historical Perspective*. Journal of Music Theory, 42(2), 167–180.
//! - Toussaint, G. (2005). *The Euclidean Algorithm Generates Traditional Musical
//!   Rhythms*. Proceedings of BRIDGES: Mathematical Connections in Art, Music,
//!   and Science.
//! - Sethares, W. A. (2005). *Tuning, Timbre, Spectrum, Scale* (2nd ed.).
//!   Springer.

pub mod rhythm;
pub mod roughness;
pub mod tonnetz;
pub mod tuning;

pub use rhythm::bjorklund_rhythm_into;
pub use roughness::{Partial, plomp_levelt_pair_roughness, plomp_levelt_spectrum_roughness};
pub use tonnetz::{TonnetzOp, Triad, TriadMode, apply_sequence};
pub use tuning::{
    PrimeLimitRatio, harmonic_cycle_comma_drift_cents, pythagorean_comma, syntonic_comma,
};

use pure_math::theory_verification;

theory_verification!(
    module = "analytics",
    constants = {
        SYNTONIC_COMMA_RATIO = 81.0 / 80.0;
        PYTHAGOREAN_COMMA_RATIO = 531_441.0 / 524_288.0;
    },
    test = {
        let sc = super::syntonic_comma();
        let pc = super::pythagorean_comma();
        assert!((sc.as_f64() - SYNTONIC_COMMA_RATIO).abs() < 1e-12);
        assert!((pc.as_f64() - PYTHAGOREAN_COMMA_RATIO).abs() < 1e-12);
    }
);

#[cfg(test)]
mod tests;
