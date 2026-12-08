#![doc = include_str!("../README.md")]
// [cite:clinical_trials_statistics]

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
        pub use crate::error::{
            CopulaError, EloError, FinanceError, Glicko2Error, KellyError, MarketPricingError,
            OptionPricingError, PortfolioError,
        };
        pub use ::pure_math::__doctest_facade::error::*;
    }
    /// Doctest prelude re-exports.
    pub mod prelude {
        pub use crate::error::{
            CopulaError, EloError, FinanceError, Glicko2Error, KellyError, MarketPricingError,
            OptionPricingError, PortfolioError,
        };
        pub use ::pure_math::__doctest_facade::prelude::*;
    }
    /// Historical `applied` shim for doctests.
    pub mod applied {
        pub use crate::finance::portfolio;
    }
    /// Historical `pure_math` shim for doctests.
    pub mod pure_math {
        pub use ::pure_math::pure_math::{
            algebra, algorithmic_information, analysis, differential_geometry, elliptic_curves,
            graph_theory, hyperbolic, knot_theory, number_theory, special_functions, tensor,
        };
        /// Historical `pure_math::statistics` shim including finance modules.
        pub mod statistics {
            pub use crate::finance::{black_scholes, copula, elo, glicko2, kelly, market_pricing};
            pub use ::pure_math::pure_math::statistics::*;
        }
    }
    pub use crate::finance;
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
