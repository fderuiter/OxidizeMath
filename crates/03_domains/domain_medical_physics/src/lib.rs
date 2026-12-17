#![doc = include_str!("../README.md")]
/// Typed medical physics errors across dose-fluence modeling and respiratory beam gating.
pub mod error;
/// Radiotherapy dose kernels, IMRT optimization, optical motion tracking, respiratory gating, and MRI simulation.
pub mod medical_physics;

/// Convenience re-exports of core `domain_medical_physics` modules and error types.
pub mod prelude {
    pub use crate::error::*;
    pub use crate::medical_physics::*;
}

#[doc(hidden)]
pub mod __doctest_facade {
    pub mod error {
        pub use crate::error::*;
        pub use ::pure_math::__doctest_facade::error::*;
        pub use engine_opt::error::FitError;
    }
    pub mod prelude {
        pub use crate::error::*;
        pub use ::pure_math::__doctest_facade::prelude::*;
        pub use engine_opt::fit::FitModel;
    }
    pub use crate::medical_physics as physics;
    pub use ::pure_math::__doctest_facade::*;
    pub use engine_linalg;
    pub use engine_linalg::nalgebra;
    pub use engine_opt::fit;
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

#[cfg(test)]
pub(crate) static VERIFIED_ALLOC_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());
