// [cite:cs]
//! Bit-packed `BloomFilter` and static 3-wise `XorFilter` over [`math_memory::OwnedByteArena`].

use super::mix64;
use crate::error::StreamingError;
use math_memory::{ArenaLayout, ArenaRegion, OwnedByteArena};

/// Space-efficient probabilistic set-membership `BloomFilter` backed by [`OwnedByteArena`].
///
/// ## Mathematical Formulation
/// Sets $k$ bit positions $h_i(x) = (h_1(x) + i\,h_2(x)) \bmod m$ via Kirsch-Mitzenmacher
/// double hashing, yielding zero false negatives and theoretical false-positive rate
/// $(1 - e^{-k n / m})^k$.
///
/// Reference: Bloom (1970), DOI: `10.1145/362686.362692`; Kirsch & Mitzenmacher (2008),
/// DOI: `10.1002/rsa.20208`; see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Zero false negatives guaranteed; deterministic SplitMix64 double hashing.
///
/// # Domain of Validity
/// Requires `num_bits >= 64` and `num_hashes >= 1`.
#[derive(Clone, Debug)]
pub struct BloomFilter {
    num_bits: usize,
    num_hashes: usize,
    seed: u64,
    arena: OwnedByteArena,
    words: ArenaRegion<u64>,
}

impl BloomFilter {
    /// Creates an empty [`BloomFilter`] with `num_bits` bits and `num_hashes` probes.
    pub fn new(num_bits: usize, num_hashes: usize) -> Result<Self, StreamingError> {
        if num_bits < 64 || num_hashes == 0 {
            return Err(StreamingError::InvalidParameter {
                name: "bloom_params",
                value: num_bits as f64,
            });
        }
        let num_words = num_bits.div_ceil(64);
        let mut layout = ArenaLayout::new();
        let words = layout.reserve::<u64>(num_words)?;
        let mut arena = OwnedByteArena::new();
        arena.ensure_layout(&layout);
        arena.raw_cursor().region_mut(words).fill(0);
        Ok(Self {
            num_bits,
            num_hashes,
            seed: 0x243f_6a88_85a3_08d3,
            arena,
            words,
        })
    }

    /// Creates a [`BloomFilter`] sized for `expected_items` and target false-positive rate `fpr`.
    pub fn with_fpr(expected_items: usize, fpr: f64) -> Result<Self, StreamingError> {
        if expected_items == 0 || !fpr.is_finite() || fpr <= 0.0 || fpr >= 1.0 {
            return Err(StreamingError::InvalidParameter {
                name: "fpr",
                value: fpr,
            });
        }
        let ln2 = core::f64::consts::LN_2;
        let bits = (-(expected_items as f64) * fpr.ln() / (ln2 * ln2)).ceil() as usize;
        let hashes = (((bits as f64) / (expected_items as f64)) * ln2).round() as usize;
        Self::new(bits.max(64), hashes.clamp(1, 16))
    }

    /// Inserts a 64-bit key with **zero heap allocations**.
    #[verified_engine::verified]
    pub fn insert_u64(&mut self, key: u64) {
        debug_assert!(self.num_bits >= 64 && self.num_hashes >= 1);
        let h1 = mix64(key ^ self.seed);
        let h2 = mix64(h1 ^ 0x1319_8a2e_0370_7344) | 1;
        let w_reg = self.words;
        let words = self.arena.raw_cursor().region_mut(w_reg);
        for i in 0..self.num_hashes {
            let bit = (h1.wrapping_add((i as u64).wrapping_mul(h2)) as usize) % self.num_bits;
            words[bit / 64] |= 1u64 << (bit % 64);
        }
    }

    /// Tests set membership with zero false negatives and **zero heap allocations**.
    #[must_use]
    #[verified_engine::verified]
    pub fn contains_u64(&self, key: u64) -> bool {
        debug_assert!(self.num_bits >= 64 && self.num_hashes >= 1);
        let h1 = mix64(key ^ self.seed);
        let h2 = mix64(h1 ^ 0x1319_8a2e_0370_7344) | 1;
        let words = self.arena.region_slice(self.words);
        for i in 0..self.num_hashes {
            let bit = (h1.wrapping_add((i as u64).wrapping_mul(h2)) as usize) % self.num_bits;
            if (words[bit / 64] & (1u64 << (bit % 64))) == 0 {
                return false;
            }
        }
        true
    }
}

/// Static 3-wise 8-bit `XorFilter` (Graf & Lemire 2020) backed by [`OwnedByteArena`].
///
/// ## Mathematical Formulation
/// Constructs an immutable fingerprint array $B$ of length $3 L \approx 1.23\,|S| + 32$ via
/// 3-uniform hypergraph peeling such that for every $x \in S$:
/// $$B[h_0(x)] \oplus B[L + h_1(x)] \oplus B[2L + h_2(x)] = \operatorname{fp}_8(x),$$
/// achieving zero false negatives and $\approx 1/256 \approx 0.39\%$ false-positive rate in
/// $9.84$ bits/key.
///
/// Reference: Graf & Lemire (2020), DOI: `10.1145/3376122`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Retries deterministic SplitMix64 seeds until the 3-partite hypergraph peels completely;
/// queries execute in $O(1)$ time with zero heap allocations.
///
/// # Domain of Validity
/// Requires a static slice of distinct `u64` keys (duplicates should be deduplicated by the caller).
#[derive(Clone, Debug)]
pub struct XorFilter {
    block_len: usize,
    seed: u64,
    arena: OwnedByteArena,
    fingerprints: ArenaRegion<u8>,
}

#[inline]
#[verified_engine::verified]
fn xor_slots(key: u64, seed: u64, block_len: usize) -> ([usize; 3], u8) {
    debug_assert!(block_len > 0);
    let h = mix64(key ^ seed);
    let h1 = mix64(h ^ 0x5555_5555_5555_5555);
    let h2 = mix64(h1 ^ 0xaaaa_aaaa_aaaa_aaaa);
    let i0 = (h as usize) % block_len;
    let i1 = block_len + ((h1 as usize) % block_len);
    let i2 = 2 * block_len + ((h2 as usize) % block_len);
    let fp = ((h ^ (h >> 32)) & 0xff) as u8;
    ([i0, i1, i2], fp)
}

fn try_peel_xor(keys: &[u64], seed: u64, block_len: usize) -> Option<Vec<u8>> {
    let total = 3 * block_len;
    let mut xor_mask = vec![0u64; total];
    let mut count = vec![0u32; total];
    for &k in keys {
        let (slots, _) = xor_slots(k, seed, block_len);
        for s in slots {
            xor_mask[s] ^= k;
            count[s] += 1;
        }
    }
    let mut queue = Vec::with_capacity(total);
    for (idx, &c) in count.iter().enumerate() {
        if c == 1 {
            queue.push(idx);
        }
    }
    let mut stack = Vec::with_capacity(keys.len());
    let mut head = 0usize;
    while head < queue.len() {
        let slot = queue[head];
        head += 1;
        if count[slot] != 1 {
            continue;
        }
        let k = xor_mask[slot];
        stack.push((k, slot));
        let (slots, _) = xor_slots(k, seed, block_len);
        for s in slots {
            xor_mask[s] ^= k;
            count[s] -= 1;
            if count[s] == 1 {
                queue.push(s);
            }
        }
    }
    if stack.len() != keys.len() {
        return None;
    }
    let mut fp_arr = vec![0u8; total];
    for &(k, target_slot) in stack.iter().rev() {
        let (slots, fp) = xor_slots(k, seed, block_len);
        let mut val = fp;
        for s in slots {
            if s != target_slot {
                val ^= fp_arr[s];
            }
        }
        fp_arr[target_slot] = val;
    }
    Some(fp_arr)
}

impl XorFilter {
    /// Builds a static 8-bit [`XorFilter`] over `keys` backed by [`OwnedByteArena`].
    pub fn build_from_keys(keys: &[u64]) -> Result<Self, StreamingError> {
        let cap = ((keys.len() as f64 * 1.23).ceil() as usize).saturating_add(32);
        let block_len = cap.div_ceil(3).max(4);
        let max_attempts = 32usize;
        for attempt in 0..max_attempts {
            let seed = mix64(0x7065_656c_u64.wrapping_add(attempt as u64));
            if let Some(fp_vec) = try_peel_xor(keys, seed, block_len) {
                let mut layout = ArenaLayout::new();
                let fingerprints = layout.reserve::<u8>(fp_vec.len())?;
                let mut arena = OwnedByteArena::new();
                arena.ensure_layout(&layout);
                arena
                    .raw_cursor()
                    .region_mut(fingerprints)
                    .copy_from_slice(&fp_vec);
                return Ok(Self {
                    block_len,
                    seed,
                    arena,
                    fingerprints,
                });
            }
        }
        Err(StreamingError::BuildFailed {
            attempts: max_attempts,
        })
    }

    /// Tests membership of `key` in $O(1)$ time with **zero heap allocations**.
    #[must_use]
    #[verified_engine::verified]
    pub fn contains_u64(&self, key: u64) -> bool {
        debug_assert!(self.block_len > 0);
        let (slots, fp) = xor_slots(key, self.seed, self.block_len);
        let arr = self.arena.region_slice(self.fingerprints);
        (arr[slots[0]] ^ arr[slots[1]] ^ arr[slots[2]]) == fp
    }
}
