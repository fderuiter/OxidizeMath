//! Zero-allocation `#![no_std]` ChaCha8 random streams, generic IEEE-754 scalar samplers,
//! and borrowed-slice 64-dimensional Quasi-Monte Carlo (QMC) views over compact static tables.
// [cite:clinical_trials_statistics]
#![no_std]
#![doc = include_str!("../README.md")]
#![cfg_attr(any(), verified(opt_out = "no_std_engine"))]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(test)]
extern crate std;

/// Quasi-Monte Carlo (`SobolView`, `HaltonView`, `NiederreiterView`) generators and tables.
///
/// # Example
///
/// ```rust
/// use math_rng::{HaltonView, radical_inverse};
///
/// assert!((radical_inverse(1, 2).expect("base 2") - 0.5).abs() < 1e-12);
/// let mut shifts = [0.0_f64; 2];
/// let halton = HaltonView::new(2, &mut shifts).expect("2D Halton view");
/// let mut pt = [0.0_f64; 2];
/// halton.point_at(1, &mut pt).expect("first Halton point");
/// assert!(pt[0] > 0.0 && pt[0] < 1.0);
/// assert!(pt[1] > 0.0 && pt[1] < 1.0);
/// ```
pub mod qmc;
/// Deterministic `ChaCha8Rng` wrapper with orthogonal stream splitting and word seeking.
///
/// # Example
///
/// ```rust
/// use math_rng::{BASE_SEED, OxidizeRng, Rng};
///
/// let mut a = OxidizeRng::new(BASE_SEED);
/// let mut b = OxidizeRng::new(BASE_SEED);
/// assert_eq!(a.next_u64(), b.next_u64());
/// let mut split = OxidizeRng::new(BASE_SEED).with_stream(7);
/// assert_ne!(split.next_u64(), a.next_u64());
/// ```
pub mod rng;
/// Generic `f32`/`f64` uniform, symmetric, Gaussian, and unbiased bounded-index samplers.
///
/// # Example
///
/// ```rust
/// use math_rng::{BASE_SEED, OxidizeRng, sample_bounded_usize, sample_closed_open};
///
/// let mut rng = OxidizeRng::new(BASE_SEED);
/// let u: f64 = sample_closed_open(&mut rng);
/// assert!((0.0..1.0).contains(&u));
/// let idx = sample_bounded_usize(&mut rng, 16);
/// assert!(idx < 16);
/// ```
pub mod scalar;
/// Stateless 53-bit nested hash Owen scrambling and prime-radix Faure-Owen permutations.
///
/// # Example
///
/// ```rust
/// use math_rng::{owen_scramble_53, splitmix64};
///
/// let key = splitmix64(42);
/// let scrambled = owen_scramble_53(0x0010_0000_0000_0000, key, 0);
/// assert!(scrambled < (1_u64 << 53));
/// ```
pub mod scramble;

pub use qmc::{
    FIRST_64_PRIMES, HaltonView, MAX_HALTON_DIM, MAX_NIEDERREITER_DIM, MAX_QMC_DIM, MAX_SOBOL_DIM,
    NiederreiterView, QmcError, SobolView, radical_inverse,
};
#[cfg(feature = "alloc")]
pub use qmc::{HaltonSequence, NiederreiterSequence, SobolSequence};
pub use rand_core::{CryptoRng, Rng, SeedableRng, TryCryptoRng, TryRng};
pub use rng::{BASE_SEED, OxidizeRng};
pub use scalar::{
    RngError, RngScalar, fill_cranley_patterson_shifts, sample_bounded_u64, sample_bounded_usize,
    sample_closed_open, sample_open, sample_standard_normal, sample_standard_normal_f64,
    sample_symmetric_open, try_sample_bounded_u64, try_sample_bounded_usize,
};
pub use scramble::{dyadic_53_to_shifted_open, owen_scramble_53, splitmix64, torus_shift_open};

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_qmc;
