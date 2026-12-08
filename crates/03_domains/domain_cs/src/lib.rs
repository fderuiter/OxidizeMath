#![doc = include_str!("../README.md")]
// [cite:cs]

/// Arena-backed Computer Science solvers: post-quantum cryptography, codecs, and formal verification.
///
/// ```rust
/// # use domain_cs::__doctest_facade as oxidizemath;
/// use oxidizemath::cs::coding::crc32_ieee;
///
/// assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
/// ```
pub mod cs;
/// Typed domain errors and umbrella diagnostics for `domain_cs`.
pub mod error;

/// Convenience re-exports of core `domain_cs` modules and error types.
pub mod prelude {
    pub use crate::cs::*;
    pub use crate::error::*;
}

/// Hidden facade re-exporting workspace modules under `oxidizemath` / `math_explorer` for doctests.
#[doc(hidden)]
pub mod __doctest_facade {
    /// Doctest error re-exports.
    pub mod error {
        pub use crate::error::*;
        pub use ::pure_math::__doctest_facade::error::*;
    }
    /// Doctest prelude re-exports.
    pub mod prelude {
        pub use crate::error::*;
        pub use ::pure_math::__doctest_facade::prelude::*;
    }
    pub use crate::cs;
    pub use ::pure_math::__doctest_facade::{
        ast, bootstrap, constants, diagnostics, math_kernel, math_memory, math_scalars, math_types,
        mesh, monte_carlo, nalgebra, num_complex, petgraph, poi, primitives, pure_math, qmc, rand,
        registry, rng, series, wigner,
    };
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;
