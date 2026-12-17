#![doc = include_str!("../README.md")]
/// Typed domain errors across high-energy relativity, nuclear, quantum, solid-state, and Standard Model modules.
pub mod error;
/// High-energy relativity, nuclear structure, quantum mechanics, solid-state physics, and Standard Model solvers.
pub mod quantum;

/// Convenience re-exports of core `domain_quantum` modules and error types.
pub mod prelude {
    pub use crate::error::*;
    pub use crate::quantum::*;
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
    pub use crate::quantum as physics;
    pub use ::pure_math::__doctest_facade::*;
    pub use engine_linalg::nalgebra;
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
pub(crate) static VERIFIED_ALLOC_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());
