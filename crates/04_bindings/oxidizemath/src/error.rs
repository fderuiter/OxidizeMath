//! Unified feature-gated error re-exports and facade umbrella error across all OxidizeMath domains.

#[cfg(feature = "applied")]
mod applied_compat;
mod reexports;
pub use reexports::*;

/// Unified result alias defaulting to [`Error`] across active `math_explorer` features.
pub type Result<T, E = Error> = core::result::Result<T, E>;

#[macro_use]
mod impls;
#[macro_use]
mod domain_variants;
#[macro_use]
mod core_variants;
mod conversions;

with_core_error_variants! {
    io: {
        /// Standard I/O error (e.g., mesh export or file serialization).
        Io(std::io::Error),
    }
}
