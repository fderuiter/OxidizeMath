#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]

pub use oxidizemath::*;

#[cfg(all(test, feature = "std"))]
#[global_allocator]
static TEST_ALLOCATOR: oxidizemath::verified_engine::allocator::VerifiedAllocator =
    oxidizemath::verified_engine::allocator::VerifiedAllocator;
