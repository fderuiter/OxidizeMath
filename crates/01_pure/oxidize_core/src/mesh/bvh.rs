//! Iterative Surface-Area-Heuristic (SAH) Bounding Volume Hierarchy (`FlatBvh`) over
//! [`math_memory::OwnedByteArena`] for logarithmic-time zero-allocation 3D spatial queries.
// [cite:pure_math]

#[path = "bvh_build.rs"]
mod bvh_build;

use super::Surface;
use bvh_build::{MAX_STACK, build_nodes_iterative};
use math_memory::{ArenaLayout, ArenaRegion, OwnedByteArena};

/// Traversal counters recorded by [`FlatBvh::shortest_distance_with_stats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BvhQueryStats {
    /// Number of BVH nodes inspected during traversal.
    pub nodes_visited: usize,
    /// Number of leaf primitives whose distance was evaluated.
    pub points_tested: usize,
}

#[inline]
#[verified_engine::verified]
fn point_aabb_dist_sq(p: &[f64; 3], min: &[f64; 3], max: &[f64; 3]) -> f64 {
    let mut sum = 0.0;
    for a in 0..3 {
        let d = if p[a] < min[a] {
            min[a] - p[a]
        } else if p[a] > max[a] {
            p[a] - max[a]
        } else {
            0.0
        };
        sum += d * d;
    }
    sum
}

#[inline]
#[verified_engine::verified]
fn aabb_overlaps(a_min: &[f64; 3], a_max: &[f64; 3], b_min: &[f64; 3], b_max: &[f64; 3]) -> bool {
    a_min[0] <= b_max[0]
        && a_max[0] >= b_min[0]
        && a_min[1] <= b_max[1]
        && a_max[1] >= b_min[1]
        && a_min[2] <= b_max[2]
        && a_max[2] >= b_min[2]
}

/// Iterative Surface-Area-Heuristic (SAH) Bounding Volume Hierarchy backed by one
/// [`OwnedByteArena`] for zero-allocation 3D nearest-neighbor and AABB queries.
///
/// # Example
/// ```rust
/// use oxidize_core::mesh::FlatBvh;
///
/// let pts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [100.0, 0.0, 0.0]];
/// let bvh = FlatBvh::from_points(&pts);
/// assert!((bvh.shortest_distance(&[0.25, 0.0, 0.0]) - 0.25).abs() < 1e-12);
/// ```
#[derive(Clone, Debug, Default)]
pub struct FlatBvh {
    arena: OwnedByteArena,
    node_min: ArenaRegion<[f64; 3]>,
    node_max: ArenaRegion<[f64; 3]>,
    node_meta: ArenaRegion<[u32; 3]>,
    points: ArenaRegion<[f64; 3]>,
    indices: ArenaRegion<usize>,
    node_count: usize,
    point_count: usize,
    max_points: usize,
}

impl FlatBvh {
    /// Creates an empty unallocated [`FlatBvh`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            arena: OwnedByteArena::new(),
            node_min: ArenaRegion::empty(),
            node_max: ArenaRegion::empty(),
            node_meta: ArenaRegion::empty(),
            points: ArenaRegion::empty(),
            indices: ArenaRegion::empty(),
            node_count: 0,
            point_count: 0,
            max_points: 0,
        }
    }

    /// Preallocates contiguous arena storage for up to `max_points` 3D points.
    #[must_use]
    pub fn with_capacity(max_points: usize) -> Self {
        let mut bvh = Self::new();
        bvh.ensure_capacity(max_points);
        bvh
    }

    /// Builds a [`FlatBvh`] over `points`.
    #[must_use]
    pub fn from_points(points: &[[f64; 3]]) -> Self {
        let mut bvh = Self::with_capacity(points.len());
        let _ = bvh.build_in_place(points);
        bvh
    }

    /// Builds a [`FlatBvh`] over `surface.vertices`.
    #[must_use]
    pub fn from_surface(surface: &Surface) -> Self {
        Self::from_points(&surface.vertices)
    }

    /// Fallibly grows internal [`OwnedByteArena`] capacity to index at least `max_points` points.
    pub fn try_ensure_capacity(
        &mut self,
        max_points: usize,
    ) -> Result<(), math_memory::ArenaError> {
        if max_points <= self.max_points && (max_points > 0 || self.arena.byte_capacity() > 0) {
            return Ok(());
        }
        let max_nodes = max_points.saturating_mul(2).max(1);
        let mut layout = ArenaLayout::new();
        self.node_min = layout.reserve::<[f64; 3]>(max_nodes)?;
        self.node_max = layout.reserve::<[f64; 3]>(max_nodes)?;
        self.node_meta = layout.reserve::<[u32; 3]>(max_nodes)?;
        self.points = layout.reserve::<[f64; 3]>(max_points)?;
        self.indices = layout.reserve::<usize>(max_points)?;
        self.arena.ensure_layout(&layout);
        self.max_points = max_points;
        Ok(())
    }

    /// Grows internal [`OwnedByteArena`] capacity to index at least `max_points` points.
    pub fn ensure_capacity(&mut self, max_points: usize) {
        self.try_ensure_capacity(max_points)
            .expect("FlatBvh arena layout overflow");
    }

    /// Rebuilds the SAH hierarchy in-place from `input_points` with **zero heap allocations**.
    ///
    /// Returns `false` if preallocated capacity is smaller than `input_points.len()`.
    #[verified_engine::verified]
    pub fn build_in_place(&mut self, input_points: &[[f64; 3]]) -> bool {
        let n = input_points.len();
        if n > self.max_points {
            return false;
        }
        self.point_count = n;
        if n == 0 {
            self.node_count = 0;
            return true;
        }
        let (min_reg, max_reg, meta_reg, pts_reg, idx_reg) = (
            self.node_min,
            self.node_max,
            self.node_meta,
            self.points,
            self.indices,
        );
        let mut cursor = self.arena.raw_cursor();
        let node_min = cursor.region_mut(min_reg);
        let node_max = cursor.region_mut(max_reg);
        let node_meta = cursor.region_mut(meta_reg);
        let pts = &mut cursor.region_mut(pts_reg)[..n];
        let idxs = &mut cursor.region_mut(idx_reg)[..n];
        pts.copy_from_slice(input_points);
        for (i, slot) in idxs.iter_mut().enumerate() {
            *slot = i;
        }
        self.node_count = build_nodes_iterative(node_min, node_max, node_meta, pts, idxs);
        true
    }

    /// Returns the number of indexed 3D points.
    #[must_use]
    #[verified_engine::verified]
    pub const fn len(&self) -> usize {
        self.point_count
    }

    /// Returns `true` when zero points are indexed.
    #[must_use]
    #[verified_engine::verified]
    pub const fn is_empty(&self) -> bool {
        self.point_count == 0
    }

    /// Returns the number of active BVH nodes.
    #[must_use]
    #[verified_engine::verified]
    pub const fn node_count(&self) -> usize {
        self.node_count
    }

    /// Queries the nearest point `(original_index, point, distance)` with zero heap allocations.
    #[must_use]
    #[verified_engine::verified]
    pub fn nearest_point(&self, query: &[f64; 3]) -> Option<(usize, [f64; 3], f64)> {
        if self.node_count == 0 || query[0].is_nan() || query[1].is_nan() || query[2].is_nan() {
            return None;
        }
        let (best_idx, best_pt, best_sq, _) = self.traverse_nearest(query);
        Some((best_idx, best_pt, best_sq.sqrt()))
    }

    /// Queries the shortest Euclidean distance from `query` to any indexed point.
    #[must_use]
    #[verified_engine::verified]
    pub fn shortest_distance(&self, query: &[f64; 3]) -> f64 {
        self.shortest_distance_with_stats(query).0
    }

    /// Queries the shortest Euclidean distance along with traversal statistics.
    #[must_use]
    #[verified_engine::verified]
    pub fn shortest_distance_with_stats(&self, query: &[f64; 3]) -> (f64, BvhQueryStats) {
        if self.node_count == 0 {
            return (f64::INFINITY, BvhQueryStats::default());
        }
        if query[0].is_nan() || query[1].is_nan() || query[2].is_nan() {
            return (f64::NAN, BvhQueryStats::default());
        }
        let (_, _, best_sq, stats) = self.traverse_nearest(query);
        (best_sq.sqrt(), stats)
    }

    /// Writes original indices of all points inside `[min_b, max_b]` into `out_indices`.
    #[verified_engine::verified]
    pub fn query_aabb_into(
        &self,
        min_b: &[f64; 3],
        max_b: &[f64; 3],
        out_indices: &mut [usize],
    ) -> usize {
        if self.node_count == 0 || out_indices.is_empty() {
            return 0;
        }
        let n_min = &self.arena.region_slice(self.node_min)[..self.node_count];
        let n_max = &self.arena.region_slice(self.node_max)[..self.node_count];
        let n_meta = &self.arena.region_slice(self.node_meta)[..self.node_count];
        let pts = &self.arena.region_slice(self.points)[..self.point_count];
        let idxs = &self.arena.region_slice(self.indices)[..self.point_count];
        let mut stack = [0u32; MAX_STACK];
        let mut sp = 1usize;
        let mut written = 0usize;
        while sp > 0 && written < out_indices.len() {
            sp -= 1;
            let ni = stack[sp] as usize;
            if !aabb_overlaps(&n_min[ni], &n_max[ni], min_b, max_b) {
                continue;
            }
            let [left_or_first, right_child, count] = n_meta[ni];
            if count > 0 {
                let start = left_or_first as usize;
                for i in start..(start + count as usize) {
                    let p = &pts[i];
                    if p[0] >= min_b[0]
                        && p[0] <= max_b[0]
                        && p[1] >= min_b[1]
                        && p[1] <= max_b[1]
                        && p[2] >= min_b[2]
                        && p[2] <= max_b[2]
                    {
                        out_indices[written] = idxs[i];
                        written += 1;
                        if written == out_indices.len() {
                            break;
                        }
                    }
                }
            } else {
                stack[sp] = right_child;
                stack[sp + 1] = left_or_first;
                sp += 2;
            }
        }
        written
    }

    #[verified_engine::verified]
    fn traverse_nearest(&self, query: &[f64; 3]) -> (usize, [f64; 3], f64, BvhQueryStats) {
        let n_min = &self.arena.region_slice(self.node_min)[..self.node_count];
        let n_max = &self.arena.region_slice(self.node_max)[..self.node_count];
        let n_meta = &self.arena.region_slice(self.node_meta)[..self.node_count];
        let pts = &self.arena.region_slice(self.points)[..self.point_count];
        let idxs = &self.arena.region_slice(self.indices)[..self.point_count];
        let mut stack = [(0u32, 0.0_f64); MAX_STACK];
        stack[0] = (0, point_aabb_dist_sq(query, &n_min[0], &n_max[0]));
        let mut sp = 1usize;
        let mut best_sq = f64::INFINITY;
        let mut best_idx = 0usize;
        let mut best_pt = [0.0; 3];
        let mut stats = BvhQueryStats::default();
        while sp > 0 {
            sp -= 1;
            let (node_idx, box_dist_sq) = stack[sp];
            if box_dist_sq > best_sq {
                continue;
            }
            stats.nodes_visited += 1;
            let [l, r, count] = n_meta[node_idx as usize];
            if count > 0 {
                let start = l as usize;
                for i in start..(start + count as usize) {
                    stats.points_tested += 1;
                    let p = pts[i];
                    let d_sq = (query[0] - p[0]).powi(2)
                        + (query[1] - p[1]).powi(2)
                        + (query[2] - p[2]).powi(2);
                    if d_sq < best_sq {
                        best_sq = d_sq;
                        best_idx = idxs[i];
                        best_pt = p;
                    }
                }
            } else {
                let dl = point_aabb_dist_sq(query, &n_min[l as usize], &n_max[l as usize]);
                let dr = point_aabb_dist_sq(query, &n_min[r as usize], &n_max[r as usize]);
                let (far, df, near, dn) = if dl <= dr {
                    (r, dr, l, dl)
                } else {
                    (l, dl, r, dr)
                };
                if df <= best_sq {
                    stack[sp] = (far, df);
                    sp += 1;
                }
                if dn <= best_sq {
                    stack[sp] = (near, dn);
                    sp += 1;
                }
            }
        }
        (best_idx, best_pt, best_sq, stats)
    }
}

#[cfg(test)]
#[path = "bvh_tests.rs"]
mod tests;
