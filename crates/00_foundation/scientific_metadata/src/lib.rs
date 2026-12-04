#![cfg_attr(not(feature = "std"), no_std)]
#![doc = include_str!("../README.md")]
//!
//! # Module Summary
//!
//! - [`theory`]: Defines [`StaticTheoryDescriptor`](theory::StaticTheoryDescriptor),
//!   [`StaticTheoryDescribable`](theory::StaticTheoryDescribable),
//!   [`ParameterConstraint`](theory::ParameterConstraint), and [`MaturityTier`](theory::MaturityTier)
//!   for `#![no_std]` zero-allocation model introspection, alongside `std`-gated `TheoryDescribable`.
//! - `citation_registry` (`feature = "std"`): Provides a thread-safe global registry for storing
//!   and querying academic citations.

/// Centralized academic citation registry module (requires `feature = "std"`).
#[cfg(feature = "std")]
pub mod citation_registry;

/// Theory description traits and parameter constraint contracts module.
pub mod theory;

/// Internal `std` type re-exports used by `#[derive(Theory)]` so `TheoryDescribable` expands cleanly
/// even when Cargo feature unification enables `scientific_metadata/std` for a `#![no_std]` crate.
#[cfg(feature = "std")]
#[doc(hidden)]
pub mod __std_reexports {
    pub use std::collections::HashMap;
    pub use std::string::{String, ToString};
}

/// Internal conditional expansion helper invoked by `#[derive(Theory)]` when `scientific_metadata`
/// is compiled with `feature = "std"`.
#[cfg(feature = "std")]
#[doc(hidden)]
#[macro_export]
macro_rules! __if_std {
    ($($tt:tt)*) => {
        $($tt)*
    };
}

/// Internal conditional expansion helper invoked by `#[derive(Theory)]` when `scientific_metadata`
/// is compiled without `feature = "std"`.
#[cfg(not(feature = "std"))]
#[doc(hidden)]
#[macro_export]
macro_rules! __if_std {
    ($($tt:tt)*) => {};
}
