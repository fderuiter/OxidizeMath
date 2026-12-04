#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]

/// Zero-allocation global allocator guard enforcing NASA Power of 10 Rule 3.
#[cfg(feature = "std")]
pub mod allocator;
/// Verified execution harness coordinating allocation locks and complexity metrics.
#[cfg(feature = "std")]
pub mod engine;
/// Runtime counters tracking calls, arithmetic operations, memory loads, and memory stores.
pub mod metrics;

#[cfg(all(test, feature = "std"))]
#[global_allocator]
static TEST_ALLOCATOR: allocator::VerifiedAllocator = allocator::VerifiedAllocator;

/// Attribute macro to enforce high-integrity verification rules (NASA Power of 10)
/// and, when the `runtime-metrics` Cargo feature is enabled, track runtime metrics
/// (call counts, arithmetic operations, and indexed loads/stores).
///
/// Functions marked with `#[verified]` are unconditionally checked at compile time for direct
/// recursion and statement limits, and preserve zero-overhead bodies in default production builds.
///
/// # Example
/// ```
/// use verified_engine::verified;
///
/// #[verified]
/// fn kinetic_energy(mass: f64, velocity: f64) -> f64 {
///     0.5 * mass * velocity * velocity
/// }
///
/// let energy = kinetic_energy(2.0, 3.0);
/// assert_eq!(energy, 9.0);
/// ```
pub use verified_engine_macros::verified;

// Re-export hidden runtime support crate for `#[derive(Theory)]` expansion in both `no_std` and `std`.
#[doc(hidden)]
pub use scientific_metadata;

/// Derive macro implementing [`scientific_metadata::theory::StaticTheoryDescribable`] unconditionally
/// (including `#![no_std]`) and `scientific_metadata::theory::TheoryDescribable` when `std` is active,
/// with compile-time validation of parameter bounds and academic citations.
///
/// # Example
/// ```
/// use verified_engine::Theory;
/// use verified_engine::scientific_metadata::theory::StaticTheoryDescribable;
///
/// #[derive(Theory)]
/// #[theory(description = "Hookean spring law", citation = "Hooke (1678)", maturity = "Certified")]
/// pub struct SpringParams {
///     #[theory(min = 0.1, max = 500.0, step = 0.5)]
///     pub stiffness: f64,
/// }
///
/// let spring = SpringParams { stiffness: 12.5 };
/// assert_eq!(spring.static_theory_description(), "Hookean spring law");
/// assert_eq!(spring.static_theory_parameters()[0].1.min, 0.1);
/// #[cfg(feature = "std")]
/// {
///     use verified_engine::scientific_metadata::theory::TheoryDescribable;
///     assert_eq!(spring.theory_description(), "Hookean spring law");
///     assert_eq!(spring.theory_parameters()["stiffness"].min, 0.1);
/// }
/// ```
pub use verified_engine_macros::Theory;

/// Attribute macro embedding labeled LaTeX equations from `papers/*.tex` into item docstrings
/// while verifying AST operator semantic alignment at compile time.
pub use verified_engine_macros::embed_theory;

#[cfg(test)]
mod no_std_tests {
    use super::scientific_metadata::theory::{MaturityTier, StaticTheoryDescribable};
    use super::{Theory, metrics, verified};

    #[derive(Theory)]
    #[theory(
        description = "Affine kernel",
        citation = "Gauss (1809)",
        maturity = "Validated"
    )]
    struct AffineKernel {
        #[theory(min = -10.0, max = 10.0, step = 0.25)]
        scale: f64,
    }

    #[verified]
    fn affine_kernel_ops(buf: &mut [u32; 2], x: u32) -> u32 {
        buf[0] = x + 1;
        buf[1] = buf[0];
        buf[1] += 3;
        let f = |v: u32| v * 2;
        f(buf[1])
    }

    #[test]
    fn verified_macro_theory_and_atomic_metrics_work_in_all_feature_modes() {
        #[cfg(feature = "std")]
        let _guard = metrics::tests::TEST_SERIAL_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let kernel = AffineKernel { scale: 2.0 };
        assert_eq!(kernel.static_theory_description(), "Affine kernel");
        assert_eq!(kernel.static_theory_citation(), "Gauss (1809)");
        assert_eq!(kernel.static_maturity_tier(), MaturityTier::Validated);
        assert_eq!(kernel.static_theory_parameters().len(), 1);

        let zero = metrics::ComplexityMetrics::new();
        assert_eq!(zero.function_calls, 0);
        assert_eq!(zero.arithmetic_ops, 0);
        assert_eq!(zero.memory_loads, 0);
        assert_eq!(zero.memory_stores, 0);
        assert_eq!(zero.heap_allocations, 0);
        assert_eq!(zero.allocated_bytes, 0);

        metrics::reset_metrics();
        metrics::enable_verification();
        let mut buf = [0_u32; 2];
        let out = affine_kernel_ops(&mut buf, 4);
        let snap = metrics::get_metrics();
        metrics::disable_verification();

        assert_eq!(out, 16);
        assert_eq!(snap.function_calls, 1);
        assert_eq!(snap.arithmetic_ops, 3);
        assert_eq!(snap.memory_loads, 3);
        assert_eq!(snap.memory_stores, 3);
    }
}
