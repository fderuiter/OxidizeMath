#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]

/// Zero-allocation global allocator guard enforcing NASA Power of 10 Rule 3.
#[cfg(feature = "std")]
pub mod allocator;
/// Verified execution harness coordinating allocation locks and complexity metrics.
#[cfg(feature = "std")]
pub mod engine;
/// Thread-local runtime counters tracking calls, arithmetic operations, and memory loads.
pub mod metrics;

/// Attribute macro to enforce high-integrity verification rules (NASA Power of 10)
/// and, when the `runtime-metrics` Cargo feature is enabled, track runtime metrics
/// (call counts, arithmetic operations, and memory loads).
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

// Re-export the macros and hidden runtime support crate for macro expansion
#[cfg(feature = "std")]
#[doc(hidden)]
pub use scientific_metadata;

/// Derive macro implementing `scientific_metadata::theory::TheoryDescribable` with compile-time
/// validation of parameter bounds and academic citations.
///
/// # Example
/// ```
/// use verified_engine::Theory;
/// use verified_engine::scientific_metadata::theory::TheoryDescribable;
///
/// #[derive(Theory)]
/// #[theory(description = "Hookean spring law", citation = "Hooke (1678)")]
/// pub struct SpringParams {
///     #[theory(min = 0.1, max = 500.0, step = 0.5)]
///     pub stiffness: f64,
/// }
///
/// let spring = SpringParams { stiffness: 12.5 };
/// assert_eq!(spring.theory_description(), "Hookean spring law");
/// assert_eq!(spring.theory_parameters()["stiffness"].min, 0.1);
/// ```
#[cfg(feature = "std")]
pub use verified_engine_macros::Theory;

/// Attribute macro embedding labeled LaTeX equations from `papers/*.tex` into item docstrings
/// while verifying AST operator semantic alignment at compile time.
pub use verified_engine_macros::embed_theory;

#[cfg(all(test, feature = "std"))]
#[global_allocator]
static TEST_ALLOCATOR: allocator::VerifiedAllocator = allocator::VerifiedAllocator;

#[cfg(test)]
mod no_std_tests {
    use super::{metrics, verified};

    #[verified]
    fn affine_step(scale: f64, x: f64, bias: f64) -> f64 {
        scale * x + bias
    }

    #[test]
    fn verified_macro_and_metrics_work_in_all_feature_modes() {
        metrics::reset_metrics();
        assert_eq!(affine_step(2.0, 3.5, 1.0), 8.0);
        let zero = metrics::ComplexityMetrics::new();
        assert_eq!(zero.function_calls, 0);
        assert_eq!(zero.arithmetic_ops, 0);
        assert_eq!(zero.memory_loads, 0);
        assert_eq!(zero.heap_allocations, 0);
        assert_eq!(zero.allocated_bytes, 0);
    }
}
