// [cite:cs]
//! Sublinear deterministic streaming sketches over [`math_memory::OwnedByteArena`]:
//! `HyperLogLog`, `CountMinSketch`, `BloomFilter`, static `XorFilter`, `TDigest`, and `KllSketch`.

/// Probabilistic membership filters (`BloomFilter`) and static 3-wise `XorFilter`.
pub mod filters;
/// Cardinality (`HyperLogLog`) and frequency (`CountMinSketch`) sketches.
pub mod hll_cms;
/// Tail-quantile (`TDigest`) and streaming order-statistic (`KllSketch`) summaries.
pub mod quantiles;

pub use filters::{BloomFilter, XorFilter};
pub use hll_cms::{CountMinSketch, HyperLogLog};
pub use quantiles::{KllSketch, TDigest};

/// Deterministic SplitMix64 64-bit avalanche mixer (zero ambient entropy).
#[inline]
#[must_use]
#[verified_engine::verified]
pub(crate) const fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Deterministic seeded 64-bit hash over an arbitrary byte slice.
#[inline]
#[must_use]
#[verified_engine::verified]
pub(crate) fn hash_bytes_seeded(bytes: &[u8], seed: u64) -> u64 {
    let mut h = mix64(seed ^ (bytes.len() as u64));
    for &b in bytes {
        h = mix64(h ^ (b as u64));
    }
    h
}
