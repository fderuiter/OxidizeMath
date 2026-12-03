#![doc = include_str!("../README.md")]

pub use oxidizemath::*;

#[cfg(test)]
#[global_allocator]
static TEST_ALLOCATOR: oxidizemath::verified_engine::allocator::VerifiedAllocator =
    oxidizemath::verified_engine::allocator::VerifiedAllocator;
