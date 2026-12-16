#![doc = include_str!("../README.md")]
pub mod biology;
/// Typed biological, electrophysiological, kinetic, and reaction-diffusion errors.
pub mod error;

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
    pub use crate::biology;
    pub use ::pure_math::__doctest_facade::*;
}

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;
