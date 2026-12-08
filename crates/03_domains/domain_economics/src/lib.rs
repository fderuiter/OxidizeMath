#![doc = include_str!("../README.md")]
// [cite:economics]

/// Economics, econometrics, time series, macroeconomics, game theory, and social choice.
pub mod economics;
/// Typed domain errors and umbrella diagnostics for `domain_economics`.
pub mod error;

/// Convenience re-exports of core `domain_economics` modules and error types.
pub mod prelude {
    pub use crate::economics::*;
    pub use crate::error::*;
}

/// Hidden facade re-exporting workspace modules under `oxidizemath` / `math_explorer` for doctests.
#[doc(hidden)]
pub mod __doctest_facade {
    /// Doctest error re-exports.
    pub mod error {
        pub use crate::error::*;
        pub use ::pure_math::__doctest_facade::error::*;
        pub use engine_diffeq::{DiffeqError, KalmanError};
        pub use engine_linalg::LinalgError;
        pub use engine_opt::error::OptError;
        pub use engine_pde::PdeError;
    }
    /// Doctest prelude re-exports.
    pub mod prelude {
        pub use crate::error::*;
        pub use ::pure_math::__doctest_facade::prelude::*;
    }
    /// Doctest compatibility re-export for relocated `applied::game_theory` paths.
    pub mod applied {
        pub use crate::economics::game_theory;
    }
    pub use crate::economics;
    pub use ::pure_math::__doctest_facade::{
        ast, bootstrap, constants, diagnostics, math_kernel, math_memory, math_scalars, math_types,
        mesh, monte_carlo, num_complex, petgraph, poi, primitives, pure_math, qmc, rand, registry,
        rng, series, wigner,
    };
    pub use engine_diffeq;
    pub use engine_linalg;
    pub use engine_linalg::nalgebra;
    pub use engine_opt;
    pub use engine_pde;
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
pub(crate) static VERIFIED_ENGINE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) static VERIFIED_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
