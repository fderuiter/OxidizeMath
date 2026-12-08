#![doc = include_str!("../README.md")]
pub mod climate;
pub mod error;

/// Prelude exports for the climate modeling domain.
pub mod prelude {
    pub use crate::climate::*;
    pub use crate::error::ClimateError;
}

#[doc(hidden)]
pub mod __doctest_facade {
    pub mod error {
        pub use crate::error::*;
        pub use ::pure_math::__doctest_facade::error::*;
    }
    pub mod prelude {
        pub use crate::error::*;
        pub use ::pure_math::__doctest_facade::prelude::*;
    }
    pub use crate::climate;
    pub use ::engine_linalg::nalgebra;
    pub use ::pure_math::__doctest_facade::{
        ast, constants, diagnostics, math_kernel, math_types, mesh, num_complex, petgraph, poi,
        primitives, pure_math, rand, registry, rng, series, wigner,
    };
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
pub(crate) static VERIFIED_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
