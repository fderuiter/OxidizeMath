//! Unified feature-gated error re-exports and facade umbrella error across all OxidizeMath domains.

mod reexports;
pub use reexports::*;

/// Unified result alias defaulting to [`Error`] across active `math_explorer` features.
pub type Result<T, E = Error> = std::result::Result<T, E>;

#[macro_use]
mod impls;
#[macro_use]
mod core_variants;
#[macro_use]
mod domains_analytical;
#[macro_use]
mod domains_scientific;
#[macro_use]
mod pure_math_variants;
mod conversions;

define_sharded_facade_error! {
    io: {
        /// Standard I/O error (e.g., mesh export or file serialization).
        Io(std::io::Error),
    },
    shards: [
        facade_error_shard_core,
        facade_error_shard_domains_analytical,
        facade_error_shard_domains_scientific,
        facade_error_shard_pure_math,
    ]
}
