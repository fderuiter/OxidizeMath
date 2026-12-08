#![doc = include_str!("../README.md")]
// [cite:or]

/// Typed domain errors and umbrella diagnostics for `domain_or`.
pub mod error;
/// Operations Research solvers: routing, network flows, scheduling, and inventory control.
pub mod or;

/// Convenience re-exports of core `domain_or` modules and error types.
pub mod prelude {
    pub use crate::error::*;
    pub use crate::or::*;
}

/// Hidden facade re-exporting workspace modules under `oxidizemath` / `math_explorer` for doctests.
#[doc(hidden)]
pub mod __doctest_facade {
    /// Doctest error re-exports.
    pub mod error {
        pub use crate::error::{
            InventoryError, NetworkFlowError, OrDomainError, RoutingError, SchedulingError,
        };
        pub use ::pure_math::__doctest_facade::error::*;
        pub use engine_opt::error::OptError;
    }
    /// Doctest prelude re-exports.
    pub mod prelude {
        pub use crate::error::{
            InventoryError, NetworkFlowError, OrDomainError, RoutingError, SchedulingError,
        };
        pub use ::pure_math::__doctest_facade::prelude::*;
    }
    pub use crate::or;
    pub use ::pure_math::__doctest_facade::{
        ast, bootstrap, constants, diagnostics, math_kernel, math_memory, math_scalars, math_types,
        mesh, monte_carlo, nalgebra, num_complex, petgraph, poi, primitives, pure_math, qmc, rand,
        registry, rng, series, wigner,
    };
    pub use engine_opt;
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;
