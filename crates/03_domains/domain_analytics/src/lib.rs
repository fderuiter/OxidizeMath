#![doc = include_str!("../README.md")]
// [cite:analytics]

/// Scientific analytics, psychometrics, demography, stylometry, music theory, and sports ratings.
pub mod analytics;
/// Typed domain errors and umbrella diagnostics for `domain_analytics`.
pub mod error;

/// Convenience re-exports of core `domain_analytics` modules and error types.
pub mod prelude {
    pub use crate::analytics::*;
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
    /// Historical `applied` shim for doctests.
    pub mod applied {
        pub use crate::analytics::favoritism;
    }
    /// Historical `pure_math` shim for doctests.
    pub mod pure_math {
        pub use ::pure_math::pure_math::{
            algebra, algorithmic_information, analysis, differential_geometry, elliptic_curves,
            graph_theory, hyperbolic, knot_theory, number_theory, special_functions, tensor,
        };
        /// Historical `pure_math::statistics` shim including analytics sports modules.
        pub mod statistics {
            pub use crate::analytics::{elo, glicko2, market_pricing, match_models};
            pub use ::pure_math::pure_math::statistics::*;
        }
    }
    pub use crate::analytics;
    pub use ::pure_math::__doctest_facade::{
        ast, bootstrap, constants, diagnostics, math_kernel, math_memory, math_scalars, math_types,
        mesh, monte_carlo, nalgebra, num_complex, petgraph, poi, primitives, qmc, rand, registry,
        rng, series, wigner,
    };
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;
