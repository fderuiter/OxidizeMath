// [cite:cs]
//! Deterministic `HyperLogLog` cardinality estimator and `CountMinSketch` frequency estimator
//! backed by [`math_memory::OwnedByteArena`].

use super::{hash_bytes_seeded, mix64};
use crate::error::StreamingError;
use math_memory::{ArenaLayout, ArenaRegion, OwnedByteArena};

/// Deterministic Flajolet-Fusy-Gandouet-Meunier `HyperLogLog` cardinality sketch backed by
/// [`OwnedByteArena`] with zero post-initialization heap allocations.
///
/// ## Mathematical Formulation
/// Partitions hashed stream items into $m = 2^p$ registers ($p \in [4, 16]$), recording the
/// maximum leading-zero run $\rho(w) \ge 1$ per register, and estimates cardinality via
/// $$\hat{n} = \alpha_m m^2 \left(\sum_{j=0}^{m-1} 2^{-M_j}\right)^{-1}$$
/// with LinearCounting small-range bias correction ($V > 0$, $\hat{n} \le \frac{5}{2}m$).
///
/// Reference: Flajolet et al. (2007), *HyperLogLog: the analysis of a near-optimal cardinality
/// estimation algorithm*, DMTCS; see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Relative standard error is $\approx 1.04 / \sqrt{m}$; deterministic SplitMix64 hashing
/// guarantees identical estimates across platforms and runs.
///
/// # Domain of Validity
/// Requires precision $p \in [4, 16]$ ($16 \le m \le 65{,}536$ single-byte registers).
#[derive(Clone, Debug)]
pub struct HyperLogLog {
    precision: u8,
    num_registers: usize,
    seed: u64,
    arena: OwnedByteArena,
    registers: ArenaRegion<u8>,
}

#[inline]
#[verified_engine::verified]
fn hll_alpha(m: usize) -> f64 {
    match m {
        16 => 0.673,
        32 => 0.697,
        64 => 0.709,
        _ => 0.7213 / (1.0 + 1.079 / (m as f64)),
    }
}

impl HyperLogLog {
    /// Creates a new [`HyperLogLog`] with precision `p` ($4 \le p \le 16$, $m = 2^p$ registers).
    pub fn new(precision: u8) -> Result<Self, StreamingError> {
        Self::with_seed(precision, 0x517c_c1b7_2722_0a95)
    }

    /// Creates a new [`HyperLogLog`] with explicit deterministic `seed`.
    pub fn with_seed(precision: u8, seed: u64) -> Result<Self, StreamingError> {
        if !(4..=16).contains(&precision) {
            return Err(StreamingError::InvalidParameter {
                name: "precision",
                value: precision as f64,
            });
        }
        let num_registers = 1usize << precision;
        let mut layout = ArenaLayout::new();
        let registers = layout.reserve::<u8>(num_registers)?;
        let mut arena = OwnedByteArena::new();
        arena.ensure_layout(&layout);
        arena.raw_cursor().region_mut(registers).fill(0);
        Ok(Self {
            precision,
            num_registers,
            seed,
            arena,
            registers,
        })
    }

    /// Inserts a 64-bit integer key with **zero heap allocations**.
    #[inline]
    #[verified_engine::verified]
    pub fn insert_u64(&mut self, key: u64) {
        let h = mix64(key ^ self.seed);
        self.insert_hash(h);
    }

    /// Inserts an arbitrary byte slice with **zero heap allocations**.
    #[inline]
    #[verified_engine::verified]
    pub fn insert_bytes(&mut self, bytes: &[u8]) {
        let h = hash_bytes_seeded(bytes, self.seed);
        self.insert_hash(h);
    }

    #[inline]
    #[verified_engine::verified]
    fn insert_hash(&mut self, h: u64) {
        let p = self.precision as u32;
        let idx = (h >> (64 - p)) as usize;
        let rem = (h << p) | (1u64 << (p - 1));
        let rho = (rem.leading_zeros() + 1) as u8;
        debug_assert!(idx < self.num_registers && rho >= 1);
        let reg = self.registers;
        let regs = self.arena.raw_cursor().region_mut(reg);
        if rho > regs[idx] {
            regs[idx] = rho;
        }
    }

    /// Estimates distinct cardinality $\hat{n}$ with **zero heap allocations**.
    #[must_use]
    #[verified_engine::verified]
    pub fn estimate(&self) -> f64 {
        let regs = self.arena.region_slice(self.registers);
        let m = self.num_registers as f64;
        let mut inv_sum = 0.0_f64;
        let mut zeros = 0usize;
        for &r in regs {
            inv_sum += (-f64::from(r)).exp2();
            if r == 0 {
                zeros += 1;
            }
        }
        let raw = hll_alpha(self.num_registers) * m * m / inv_sum;
        debug_assert!(raw.is_finite() && raw >= 0.0);
        if raw <= 2.5 * m && zeros > 0 {
            let lin = m * (m / (zeros as f64)).ln();
            debug_assert!(lin.is_finite() && lin >= 0.0);
            lin
        } else {
            raw
        }
    }

    /// Merges another [`HyperLogLog`] with matching precision and seed in-place.
    #[verified_engine::verified]
    pub fn merge(&mut self, other: &Self) -> Result<(), StreamingError> {
        if self.precision != other.precision || self.seed != other.seed {
            return Err(StreamingError::IncompatibleSketch {
                reason: "HyperLogLog precision or seed mismatch",
            });
        }
        let other_regs = other.arena.region_slice(other.registers);
        let reg = self.registers;
        let regs = self.arena.raw_cursor().region_mut(reg);
        for (dst, &src) in regs.iter_mut().zip(other_regs.iter()) {
            if src > *dst {
                *dst = src;
            }
            debug_assert!(*dst >= src);
        }
        Ok(())
    }

    /// Returns the number of registers $m = 2^p$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn num_registers(&self) -> usize {
        self.num_registers
    }
}

/// Cormode-Muthukrishnan `CountMinSketch` point-frequency estimator backed by [`OwnedByteArena`].
///
/// ## Mathematical Formulation
/// Maintains a $d \times w$ array of non-negative counters with pairwise-independent row hashes
/// $h_0, \dots, h_{d-1}$; point queries return $\hat{f}(x) = \min_{0 \le r < d} C[r, h_r(x)]$,
/// guaranteeing $f(x) \le \hat{f}(x) \le f(x) + \varepsilon \|\mathbf{f}\|_1$ with probability
/// $\ge 1 - \delta$ for $w = \lceil e / \varepsilon \rceil$ and $d = \lceil \ln(1/\delta) \rceil$.
///
/// Reference: Cormode & Muthukrishnan (2005), DOI: `10.1016/j.jalgor.2003.12.001`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Never underestimates true item counts ($\hat{f}(x) \ge f(x)$); saturating addition prevents overflow.
///
/// # Domain of Validity
/// Requires `width >= 1` and `depth >= 1`.
#[derive(Clone, Debug)]
pub struct CountMinSketch {
    width: usize,
    depth: usize,
    seed: u64,
    arena: OwnedByteArena,
    table: ArenaRegion<u64>,
}

impl CountMinSketch {
    /// Creates a new `depth x width` [`CountMinSketch`] backed by [`OwnedByteArena`].
    pub fn new(width: usize, depth: usize) -> Result<Self, StreamingError> {
        Self::with_seed(width, depth, 0x9e37_79b9_7f4a_7c15)
    }

    /// Creates a new [`CountMinSketch`] with explicit deterministic `seed`.
    pub fn with_seed(width: usize, depth: usize, seed: u64) -> Result<Self, StreamingError> {
        if width == 0 || depth == 0 {
            return Err(StreamingError::InvalidParameter {
                name: "cms_dimensions",
                value: width.min(depth) as f64,
            });
        }
        let total = width
            .checked_mul(depth)
            .ok_or(StreamingError::InvalidParameter {
                name: "cms_size",
                value: f64::INFINITY,
            })?;
        let mut layout = ArenaLayout::new();
        let table = layout.reserve::<u64>(total)?;
        let mut arena = OwnedByteArena::new();
        arena.ensure_layout(&layout);
        arena.raw_cursor().region_mut(table).fill(0);
        Ok(Self {
            width,
            depth,
            seed,
            arena,
            table,
        })
    }

    /// Increments the frequency counter of `key` by `count` with **zero heap allocations**.
    #[verified_engine::verified]
    pub fn update_u64(&mut self, key: u64, count: u64) {
        let h1 = mix64(key ^ self.seed);
        let h2 = mix64(h1 ^ 0xdead_beef_cafe_babe) | 1;
        let tbl_reg = self.table;
        let tbl = self.arena.raw_cursor().region_mut(tbl_reg);
        for row in 0..self.depth {
            let col = (h1.wrapping_add((row as u64).wrapping_mul(h2)) as usize) % self.width;
            let idx = math_scalars::flatten_2d_index(row, col, self.width);
            tbl[idx] = tbl[idx].saturating_add(count);
        }
    }

    /// Estimates the frequency of `key` ($\ge$ true count) with **zero heap allocations**.
    #[must_use]
    #[verified_engine::verified]
    pub fn estimate_u64(&self, key: u64) -> u64 {
        let h1 = mix64(key ^ self.seed);
        let h2 = mix64(h1 ^ 0xdead_beef_cafe_babe) | 1;
        let tbl = self.arena.region_slice(self.table);
        let mut best = u64::MAX;
        for row in 0..self.depth {
            let col = (h1.wrapping_add((row as u64).wrapping_mul(h2)) as usize) % self.width;
            best = best.min(tbl[math_scalars::flatten_2d_index(row, col, self.width)]);
        }
        best
    }

    /// Merges another [`CountMinSketch`] of identical dimensions and seed in-place.
    #[verified_engine::verified]
    pub fn merge(&mut self, other: &Self) -> Result<(), StreamingError> {
        if self.width != other.width || self.depth != other.depth || self.seed != other.seed {
            return Err(StreamingError::IncompatibleSketch {
                reason: "CountMinSketch dimensions or seed mismatch",
            });
        }
        let other_tbl = other.arena.region_slice(other.table);
        let tbl_reg = self.table;
        let tbl = self.arena.raw_cursor().region_mut(tbl_reg);
        for (dst, &src) in tbl.iter_mut().zip(other_tbl.iter()) {
            *dst = dst.saturating_add(src);
        }
        Ok(())
    }
}
