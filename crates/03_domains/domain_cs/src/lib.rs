#![doc = include_str!("../README.md")]
// [cite:cs]

/// Arena-backed Computer Science solvers: geometry/isosurface, vision, DSP, streaming sketches,
/// distributed systems, post-quantum cryptography, channel/entropy codecs, and formal verification.
///
/// ```rust
/// # use domain_cs::__doctest_facade as oxidizemath;
/// use oxidizemath::cs::coding::crc32_ieee;
/// use oxidizemath::cs::systems::VectorClock;
///
/// assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);
/// let mut a = VectorClock::<4>::new();
/// assert_eq!(a.tick(0).expect("tick"), 1);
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
        pub use engine_linalg::LinalgError;
        pub use engine_spectral::SpectralError;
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
    pub use engine_linalg;
    pub use engine_spectral;
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;
