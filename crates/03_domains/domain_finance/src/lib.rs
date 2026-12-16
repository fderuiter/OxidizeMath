#![doc = include_str!("../README.md")]
// [cite:quantitative_finance]

/// Typed domain errors and umbrella diagnostics for `domain_finance`.
pub mod error;
/// Quantitative finance, portfolio optimization, option pricing, copulas, market pricing, and ratings.
pub mod finance;

/// Convenience re-exports of core `domain_finance` modules and error types.
pub mod prelude {
    pub use crate::error::*;
    pub use crate::finance::*;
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
        pub use crate::finance::portfolio;
    }
    /// Historical `pure_math` shim for doctests.
    pub mod pure_math {
        pub use ::pure_math::pure_math::{
            algebra, analysis, elliptic_curves, number_theory, special_functions,
        };
        /// Historical `pure_math::statistics` shim including finance modules.
        pub mod statistics {
            pub use crate::finance::{black_scholes, copula, kelly};
            pub use ::pure_math::pure_math::statistics::*;
        }
    }
    pub use crate::finance;
    pub use ::engine_linalg::nalgebra;
    pub use ::pure_math::__doctest_facade::*;
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;
