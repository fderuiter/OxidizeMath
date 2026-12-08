//! Iterative Surface-Area-Heuristic (SAH) construction helpers for [`super::FlatBvh`].
// [cite:pure_math]

pub(super) const MAX_LEAF_SIZE: usize = 4;
const SAH_BINS: usize = 8;
pub(super) const MAX_STACK: usize = 64;

#[derive(Clone, Copy)]
struct SahBin {
    min: [f64; 3],
    max: [f64; 3],
    count: usize,
}

impl SahBin {
    const fn empty() -> Self {
        Self {
            min: [f64::INFINITY; 3],
            max: [f64::NEG_INFINITY; 3],
            count: 0,
        }
    }

    #[inline]
    fn extend(&mut self, p: &[f64; 3]) {
        for (a, &v) in p.iter().enumerate() {
            self.min[a] = self.min[a].min(v);
            self.max[a] = self.max[a].max(v);
        }
        self.count += 1;
    }
}

#[inline]
#[verified_engine::verified]
fn aabb_half_area(min: &[f64; 3], max: &[f64; 3]) -> f64 {
    let dx = (max[0] - min[0]).max(0.0);
    let dy = (max[1] - min[1]).max(0.0);
    let dz = (max[2] - min[2]).max(0.0);
    dx * dy + dy * dz + dz * dx
}

#[verified_engine::verified]
fn compute_range_bounds(points: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    let mut min_b = [f64::INFINITY; 3];
    let mut max_b = [f64::NEG_INFINITY; 3];
    for p in points {
        for a in 0..3 {
            min_b[a] = min_b[a].min(p[a]);
            max_b[a] = max_b[a].max(p[a]);
        }
    }
    (min_b, max_b)
}

#[verified_engine::verified]
fn bin_points_along_axis(
    points: &[[f64; 3]],
    axis: usize,
    lo: f64,
    extent: f64,
) -> [SahBin; SAH_BINS] {
    let mut bins = [SahBin::empty(); SAH_BINS];
    let scale = (SAH_BINS as f64) / extent;
    for p in points {
        let mut idx = ((p[axis] - lo) * scale) as usize;
        if idx >= SAH_BINS {
            idx = SAH_BINS - 1;
        }
        bins[idx].extend(p);
    }
    bins
}

#[verified_engine::verified]
fn sweep_sah_bins(bins: &[SahBin; SAH_BINS], lo: f64, extent: f64) -> (f64, f64) {
    let mut left_area = [0.0; SAH_BINS - 1];
    let mut left_count = [0usize; SAH_BINS - 1];
    let mut l_min = [f64::INFINITY; 3];
    let mut l_max = [f64::NEG_INFINITY; 3];
    let mut l_cnt = 0usize;
    for i in 0..(SAH_BINS - 1) {
        if bins[i].count > 0 {
            for a in 0..3 {
                l_min[a] = l_min[a].min(bins[i].min[a]);
                l_max[a] = l_max[a].max(bins[i].max[a]);
            }
            l_cnt += bins[i].count;
        }
        left_count[i] = l_cnt;
        left_area[i] = if l_cnt > 0 {
            aabb_half_area(&l_min, &l_max)
        } else {
            0.0
        };
    }
    let mut r_min = [f64::INFINITY; 3];
    let mut r_max = [f64::NEG_INFINITY; 3];
    let mut r_cnt = 0usize;
    let mut best_cost = f64::INFINITY;
    let mut best_split = lo + 0.5 * extent;
    for i in (1..SAH_BINS).rev() {
        if bins[i].count > 0 {
            for a in 0..3 {
                r_min[a] = r_min[a].min(bins[i].min[a]);
                r_max[a] = r_max[a].max(bins[i].max[a]);
            }
            r_cnt += bins[i].count;
        }
        let lc = left_count[i - 1];
        if lc > 0 && r_cnt > 0 {
            let cost =
                left_area[i - 1] * (lc as f64) + aabb_half_area(&r_min, &r_max) * (r_cnt as f64);
            if cost < best_cost {
                best_cost = cost;
                best_split = lo + (i as f64) * (extent / (SAH_BINS as f64));
            }
        }
    }
    (best_cost, best_split)
}

#[verified_engine::verified]
fn choose_sah_split(points: &[[f64; 3]], min_b: &[f64; 3], max_b: &[f64; 3]) -> (usize, f64) {
    let mut best_cost = f64::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split = 0.5 * (min_b[0] + max_b[0]);
    for axis in 0..3 {
        let extent = max_b[axis] - min_b[axis];
        if !extent.is_finite() || extent <= 1e-15 {
            continue;
        }
        let bins = bin_points_along_axis(points, axis, min_b[axis], extent);
        let (cost, split) = sweep_sah_bins(&bins, min_b[axis], extent);
        if cost < best_cost {
            best_cost = cost;
            best_axis = axis;
            best_split = split;
        }
    }
    if !best_cost.is_finite() {
        let mut max_ext = -1.0;
        for axis in 0..3 {
            let ext = max_b[axis] - min_b[axis];
            if ext > max_ext {
                max_ext = ext;
                best_axis = axis;
                best_split = 0.5 * (min_b[axis] + max_b[axis]);
            }
        }
    }
    (best_axis, best_split)
}

#[verified_engine::verified]
fn partition_range(
    points: &mut [[f64; 3]],
    indices: &mut [usize],
    axis: usize,
    split: f64,
) -> usize {
    let mut left = 0usize;
    let mut right = points.len();
    while left < right {
        if points[left][axis] < split {
            left += 1;
        } else {
            right -= 1;
            points.swap(left, right);
            indices.swap(left, right);
        }
    }
    if left == 0 || left == points.len() {
        points.len() / 2
    } else {
        left
    }
}

#[verified_engine::verified]
pub(super) fn build_nodes_iterative(
    node_min: &mut [[f64; 3]],
    node_max: &mut [[f64; 3]],
    node_meta: &mut [[u32; 3]],
    points: &mut [[f64; 3]],
    indices: &mut [usize],
) -> usize {
    if points.is_empty() {
        return 0;
    }
    let mut stack = [(0usize, 0usize, 0usize); MAX_STACK];
    let mut sp = 1usize;
    let mut next_node = 1usize;
    stack[0] = (0, 0, points.len());
    while sp > 0 {
        sp -= 1;
        let (node_idx, start, len) = stack[sp];
        let (min_b, max_b) = compute_range_bounds(&points[start..start + len]);
        let can_split =
            len > MAX_LEAF_SIZE && next_node + 2 <= node_min.len() && sp + 2 <= MAX_STACK;
        if !can_split {
            node_min[node_idx] = min_b;
            node_max[node_idx] = max_b;
            node_meta[node_idx] = [start as u32, 0, len as u32];
            continue;
        }
        let (best_axis, best_split) = choose_sah_split(&points[start..start + len], &min_b, &max_b);
        let mid_rel = partition_range(
            &mut points[start..start + len],
            &mut indices[start..start + len],
            best_axis,
            best_split,
        );
        let left_child = next_node;
        let right_child = next_node + 1;
        next_node += 2;
        node_min[node_idx] = min_b;
        node_max[node_idx] = max_b;
        node_meta[node_idx] = [left_child as u32, right_child as u32, 0];
        stack[sp] = (right_child, start + mid_rel, len - mid_rel);
        stack[sp + 1] = (left_child, start, mid_rel);
        sp += 2;
    }
    next_node
}
