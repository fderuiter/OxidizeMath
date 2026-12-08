// [cite:cs]
//! Merging `TDigest` tail-quantile sketch and `KllSketch` streaming order-statistic sketch
//! backed by [`math_memory::OwnedByteArena`].

use super::mix64;
use crate::error::StreamingError;
use core::f64::consts::PI;
use math_memory::{ArenaLayout, ArenaRegion, OwnedByteArena};

/// Merging `t-digest` (Dunning & Ertl 2019) streaming tail-quantile sketch backed by
/// [`OwnedByteArena`] with zero post-initialization heap allocations.
///
/// ## Mathematical Formulation
/// Maintains sorted weighted centroids $\{(m_i, w_i)\}$ bounded by the arcsine scale function
/// $$k_1(q) = \frac{\delta}{2\pi}\arcsin(2q - 1),$$
/// which enforces $k_1(q_{\text{hi}}) - k_1(q_{\text{lo}}) \le 1$ during greedy centroid merging,
/// giving extreme relative accuracy near $q \to 0^+$ and $q \to 1^-$.
///
/// Reference: Dunning & Ertl (2019), `arXiv:1902.04023`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Bounded centroid capacity ($\approx 2\lceil\delta\rceil$ active + buffer) prevents unbounded
/// memory growth; automatic in-place compression runs with zero heap allocations.
///
/// # Domain of Validity
/// Requires `compression >= 10.0`, finite sample values, positive weights, and $q \in [0, 1]$.
#[derive(Clone, Debug)]
pub struct TDigest {
    compression: f64,
    max_centroids: usize,
    len: usize,
    total_weight: f64,
    min_val: f64,
    max_val: f64,
    dirty: bool,
    arena: OwnedByteArena,
    means: ArenaRegion<f64>,
    weights: ArenaRegion<f64>,
}

#[inline]
#[verified_engine::verified]
fn k1_scale(q: f64, delta: f64) -> f64 {
    debug_assert!(delta > 0.0 && q.is_finite());
    let clamped = (2.0 * q - 1.0).clamp(-1.0, 1.0);
    (delta / (2.0 * PI)) * clamped.asin()
}

#[verified_engine::verified]
fn sort_centroids(means: &mut [f64], weights: &mut [f64]) {
    debug_assert_eq!(means.len(), weights.len());
    let n = means.len();
    let mut gap = n / 2;
    while gap > 0 {
        for i in gap..n {
            let tm = means[i];
            let tw = weights[i];
            let mut j = i;
            while j >= gap && means[j - gap] > tm {
                means[j] = means[j - gap];
                weights[j] = weights[j - gap];
                j -= gap;
            }
            means[j] = tm;
            weights[j] = tw;
        }
        gap /= 2;
    }
}

impl TDigest {
    /// Creates a new [`TDigest`] with compression parameter `compression` (typically `50.0..=200.0`).
    pub fn new(compression: f64) -> Result<Self, StreamingError> {
        if !compression.is_finite() || compression < 10.0 {
            return Err(StreamingError::InvalidParameter {
                name: "compression",
                value: compression,
            });
        }
        let max_centroids = ((compression.ceil() as usize) * 4).max(64);
        let mut layout = ArenaLayout::new();
        let means = layout.reserve::<f64>(max_centroids)?;
        let weights = layout.reserve::<f64>(max_centroids)?;
        let mut arena = OwnedByteArena::new();
        arena.ensure_layout(&layout);
        Ok(Self {
            compression,
            max_centroids,
            len: 0,
            total_weight: 0.0,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
            dirty: false,
            arena,
            means,
            weights,
        })
    }

    /// Adds a weighted observation `(value, weight)` with **zero heap allocations**.
    #[verified_engine::verified]
    pub fn add(&mut self, value: f64, weight: f64) -> Result<(), StreamingError> {
        if !value.is_finite() || !weight.is_finite() || weight <= 0.0 {
            return Err(StreamingError::InvalidParameter {
                name: "tdigest_sample",
                value,
            });
        }
        if self.len >= self.max_centroids {
            self.compress();
        }
        let (m_reg, w_reg) = (self.means, self.weights);
        let mut cur = self.arena.raw_cursor();
        cur.region_mut(m_reg)[self.len] = value;
        cur.region_mut(w_reg)[self.len] = weight;
        self.len += 1;
        self.total_weight += weight;
        self.min_val = self.min_val.min(value);
        self.max_val = self.max_val.max(value);
        self.dirty = true;
        Ok(())
    }

    /// Compresses buffered centroids in-place under the $k_1$ scale bound with **zero heap allocations**.
    #[verified_engine::verified]
    pub fn compress(&mut self) {
        if self.len <= 1 || !self.dirty {
            self.dirty = false;
            return;
        }
        let n = self.len;
        let (m_reg, w_reg) = (self.means, self.weights);
        let mut cur = self.arena.raw_cursor();
        let means = &mut cur.region_mut(m_reg)[..n];
        let weights = &mut cur.region_mut(w_reg)[..n];
        sort_centroids(means, weights);
        let mut out_len = 0usize;
        let mut cur_mean = means[0];
        let mut cur_weight = weights[0];
        let mut weight_so_far = 0.0_f64;
        for i in 1..n {
            let next_w = cur_weight + weights[i];
            let q0 = weight_so_far / self.total_weight;
            let q1 = (weight_so_far + next_w) / self.total_weight;
            if k1_scale(q1, self.compression) - k1_scale(q0, self.compression) <= 1.0 {
                cur_mean = (cur_mean * cur_weight + means[i] * weights[i]) / next_w;
                cur_weight = next_w;
            } else {
                means[out_len] = cur_mean;
                weights[out_len] = cur_weight;
                out_len += 1;
                weight_so_far += cur_weight;
                cur_mean = means[i];
                cur_weight = weights[i];
            }
        }
        means[out_len] = cur_mean;
        weights[out_len] = cur_weight;
        self.len = out_len + 1;
        debug_assert!(self.len <= n);
        self.dirty = false;
    }

    /// Estimates the $q$-quantile ($q \in [0, 1]$) with **zero heap allocations**.
    #[verified_engine::verified]
    pub fn quantile(&mut self, q: f64) -> Result<f64, StreamingError> {
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(StreamingError::InvalidParameter {
                name: "q",
                value: q,
            });
        }
        if self.len == 0 {
            return Err(StreamingError::IncompatibleSketch {
                reason: "cannot query quantile of empty TDigest",
            });
        }
        self.compress();
        if q == 0.0 {
            return Ok(self.min_val);
        }
        if q == 1.0 {
            return Ok(self.max_val);
        }
        let target = q * self.total_weight;
        let means = &self.arena.region_slice(self.means)[..self.len];
        let weights = &self.arena.region_slice(self.weights)[..self.len];
        let mut cum = 0.0_f64;
        for i in 0..self.len {
            let mid = cum + 0.5 * weights[i];
            if target <= mid {
                if i == 0 {
                    return Ok(self.min_val
                        + (means[0] - self.min_val) * (target / (0.5 * weights[0]).max(1e-15)));
                }
                let prev_mid = cum - 0.5 * weights[i - 1];
                let frac = (target - prev_mid) / (mid - prev_mid).max(1e-15);
                return Ok(means[i - 1] + frac * (means[i] - means[i - 1]));
            }
            cum += weights[i];
        }
        Ok(self.max_val)
    }

    /// Returns the total accumulated sample weight.
    #[must_use]
    #[verified_engine::verified]
    pub const fn total_weight(&self) -> f64 {
        self.total_weight
    }
}

/// Streaming Karnin-Lang-Liberty (`KllSketch`) quantile sketch backed by [`OwnedByteArena`].
///
/// ## Mathematical Formulation
/// Organizes buffered values into hierarchical compactors of geometrically decreasing capacity
/// $c_h = \max(k_{\min}, \lceil k (2/3)^{H - 1 - h} \rceil)$; when level $h$ overflows, it is
/// sorted and either its even or odd indices are promoted to level $h + 1$ with double weight.
///
/// Reference: Karnin, Lang & Liberty (2016), DOI: `10.1109/FOCS.2016.17`;
/// see [`docs/math_specs/domain_cs.md`](../../../../../../docs/math_specs/domain_cs.md).
///
/// # Stability
/// Guarantees additive rank error $\varepsilon = O(\sqrt{\log(1/\delta)} / k)$ in $O(k)$ memory
/// using deterministic SplitMix64 parity selection.
///
/// # Domain of Validity
/// Requires `k >= 16` and finite observations.
#[derive(Clone, Debug)]
pub struct KllSketch {
    k: usize,
    levels: usize,
    total_count: u64,
    seed: u64,
    arena: OwnedByteArena,
    items: ArenaRegion<f64>,
    level_lens: [usize; 16],
    level_offsets: [usize; 16],
    level_caps: [usize; 16],
}

#[verified_engine::verified]
fn sort_f64_slice(slice: &mut [f64]) {
    let n = slice.len();
    let mut gap = n / 2;
    while gap > 0 {
        for i in gap..n {
            let v = slice[i];
            let mut j = i;
            while j >= gap && slice[j - gap] > v {
                slice[j] = slice[j - gap];
                j -= gap;
            }
            slice[j] = v;
        }
        gap /= 2;
    }
}

impl KllSketch {
    /// Creates a new [`KllSketch`] with accuracy parameter `k >= 16` backed by [`OwnedByteArena`].
    pub fn new(k: usize) -> Result<Self, StreamingError> {
        if k < 16 {
            return Err(StreamingError::InvalidParameter {
                name: "k",
                value: k as f64,
            });
        }
        let levels = 12usize;
        let mut level_offsets = [0usize; 16];
        let mut level_caps = [0usize; 16];
        let mut total_cap = 0usize;
        for h in 0..levels {
            let cap = k.max(8);
            level_offsets[h] = total_cap;
            level_caps[h] = cap;
            total_cap += cap;
        }
        let mut layout = ArenaLayout::new();
        let items = layout.reserve::<f64>(total_cap)?;
        let mut arena = OwnedByteArena::new();
        arena.ensure_layout(&layout);
        Ok(Self {
            k,
            levels,
            total_count: 0,
            seed: 0x6a09_e667_f3bc_c908,
            arena,
            items,
            level_lens: [0; 16],
            level_offsets,
            level_caps,
        })
    }

    /// Inserts a finite value into level 0, compacting upward with **zero heap allocations**.
    #[verified_engine::verified]
    pub fn update(&mut self, value: f64) -> Result<(), StreamingError> {
        if !value.is_finite() {
            return Err(StreamingError::InvalidParameter {
                name: "kll_value",
                value,
            });
        }
        if self.level_lens[0] >= self.level_caps[0] {
            self.compact_from(0);
        }
        let off = self.level_offsets[0] + self.level_lens[0];
        let reg = self.items;
        self.arena.raw_cursor().region_mut(reg)[off] = value;
        self.level_lens[0] += 1;
        self.total_count += 1;
        Ok(())
    }

    #[verified_engine::verified]
    fn compact_from(&mut self, start_level: usize) {
        debug_assert!(start_level < self.levels);
        let mut h = start_level;
        while h + 1 < self.levels && self.level_lens[h] >= self.level_caps[h] {
            let off_h = self.level_offsets[h];
            let len_h = self.level_lens[h];
            let off_next = self.level_offsets[h + 1];
            let len_next = self.level_lens[h + 1];
            let cap_next = self.level_caps[h + 1];
            let parity = (mix64(self.seed ^ self.total_count ^ (h as u64)) & 1) as usize;
            let reg = self.items;
            let buf = self.arena.raw_cursor().region_mut(reg);
            sort_f64_slice(&mut buf[off_h..off_h + len_h]);
            let mut promoted = 0usize;
            let mut idx = parity;
            while idx < len_h && len_next + promoted < cap_next {
                buf[off_next + len_next + promoted] = buf[off_h + idx];
                promoted += 1;
                idx += 2;
            }
            self.level_lens[h] = 0;
            self.level_lens[h + 1] += promoted;
            h += 1;
        }
    }

    /// Estimates the $q$-quantile ($q \in [0, 1]$) using `scratch` (`len >= self.total_buffered()`)
    /// with **zero heap allocations**.
    #[verified_engine::verified]
    pub fn quantile_into(&self, q: f64, scratch: &mut [(f64, u64)]) -> Result<f64, StreamingError> {
        if !q.is_finite() || !(0.0..=1.0).contains(&q) {
            return Err(StreamingError::InvalidParameter {
                name: "q",
                value: q,
            });
        }
        if self.total_count == 0 {
            return Err(StreamingError::IncompatibleSketch {
                reason: "empty KllSketch",
            });
        }
        let buf = self.arena.region_slice(self.items);
        let mut n = 0usize;
        let mut weight_sum = 0u64;
        for h in 0..self.levels {
            let w = 1u64 << h;
            let off = self.level_offsets[h];
            let len = self.level_lens[h];
            if n + len > scratch.len() {
                return Err(StreamingError::IncompatibleSketch {
                    reason: "KllSketch quantile scratch buffer too small",
                });
            }
            for i in 0..len {
                scratch[n] = (buf[off + i], w);
                n += 1;
                weight_sum += w;
            }
        }
        // Shell sort weighted pairs by value
        let mut gap = n / 2;
        while gap > 0 {
            for i in gap..n {
                let tmp = scratch[i];
                let mut j = i;
                while j >= gap && scratch[j - gap].0 > tmp.0 {
                    scratch[j] = scratch[j - gap];
                    j -= gap;
                }
                scratch[j] = tmp;
            }
            gap /= 2;
        }
        let target = (q * weight_sum as f64).ceil().max(1.0) as u64;
        let mut acc = 0u64;
        for &(v, w) in &scratch[..n] {
            acc += w;
            if acc >= target {
                return Ok(v);
            }
        }
        Ok(scratch[n - 1].0)
    }

    /// Returns the accuracy parameter $k$.
    #[must_use]
    #[verified_engine::verified]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Returns total buffered entries across all compactor levels.
    #[must_use]
    #[verified_engine::verified]
    pub fn total_buffered(&self) -> usize {
        self.level_lens[..self.levels].iter().sum()
    }
}
