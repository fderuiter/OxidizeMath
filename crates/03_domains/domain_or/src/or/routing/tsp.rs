// [cite:or]
//! Exact Held-Karp bitmask DP TSP and zero-allocation 2-opt tour improvement.

use super::{TspSolution, validate_distance_matrix};
use crate::error::RoutingError;
use crate::or::OrScratch;
use crate::or::numerics::rel_tol;
use math_commons::math_kernel::types::flatten_2d_index;
use math_memory::padded_slice_bytes;

/// Maximum vertex count supported by exact bitmask Held-Karp dynamic programming.
pub const HELD_KARP_MAX_NODES: usize = 20;

/// Computes the exact byte capacity required in [`OrScratch`] for Held-Karp TSP on `n` nodes.
#[must_use]
pub const fn tsp_held_karp_scratch_bytes(n: usize) -> Option<usize> {
    if n <= 2 {
        return Some(0);
    }
    if n > HELD_KARP_MAX_NODES {
        return None;
    }
    let m = n - 1;
    let states = 1usize << m;
    let Some(cells) = states.checked_mul(m) else {
        return None;
    };
    let Some(dp_bytes) = padded_slice_bytes::<f64>(cells) else {
        return None;
    };
    let Some(parent_bytes) = padded_slice_bytes::<u32>(cells) else {
        return None;
    };
    dp_bytes.checked_add(parent_bytes)
}

#[verified_engine::verified]
fn held_karp_fill_table(n: usize, dist: &[f64], dp: &mut [f64], parent: &mut [u32]) {
    let m = n - 1;
    let states = 1usize << m;
    dp.fill(f64::INFINITY);
    for i in 0..m {
        let mask = 1usize << i;
        let idx = flatten_2d_index(i, mask, m);
        dp[idx] = dist[i + 1];
        parent[idx] = 0;
    }
    for mask in 1..states {
        if mask.count_ones() <= 1 {
            continue;
        }
        let base = mask * m;
        for last in 0..m {
            if (mask & (1usize << last)) == 0 {
                continue;
            }
            let prev_mask = mask ^ (1usize << last);
            let prev_base = prev_mask * m;
            let mut best_cost = f64::INFINITY;
            let mut best_prev = 0u32;
            for prev in 0..m {
                if (prev_mask & (1usize << prev)) == 0 {
                    continue;
                }
                let cand = dp[prev_base + prev] + dist[(prev + 1) * n + (last + 1)];
                if cand < best_cost {
                    best_cost = cand;
                    best_prev = (prev + 1) as u32;
                }
            }
            dp[base + last] = best_cost;
            parent[base + last] = best_prev;
        }
    }
}

#[verified_engine::verified]
fn held_karp_reconstruct(
    n: usize,
    dist: &[f64],
    dp: &[f64],
    parent: &[u32],
    tour_out: &mut [usize],
) -> f64 {
    let m = n - 1;
    let full_mask = (1usize << m) - 1;
    let base = full_mask * m;
    let mut best_total = f64::INFINITY;
    let mut best_last = 0usize;
    for last in 0..m {
        let cand = dp[base + last] + dist[(last + 1) * n];
        if cand < best_total {
            best_total = cand;
            best_last = last;
        }
    }
    tour_out[0] = 0;
    let mut mask = full_mask;
    let mut curr = best_last;
    for pos in (1..n).rev() {
        tour_out[pos] = curr + 1;
        let prev_node = parent[flatten_2d_index(curr, mask, m)] as usize;
        mask ^= 1usize << curr;
        if prev_node > 0 {
            curr = prev_node - 1;
        }
    }
    best_total
}

/// Solves the exact Traveling Salesman Problem via Held-Karp bitmask DP into `tour_out` with zero heap allocations.
///
/// $$
/// C(S, j) = \min_{i \in S \setminus \{j\}} \bigl[C(S \setminus \{j\}, i) + d_{ij}\bigr], \qquad
/// C^\star = \min_{j \in \{1,\dots,n-1\}} \bigl[C(\{1,\dots,n-1\}, j) + d_{j0}\bigr]
/// $$
///
/// Reference: Held & Karp (1962), DOI: `10.1137/0110015`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Evaluates $O(n^2 2^n)$ nonnegative additive transitions with deterministic tie-breaking;
/// no division or subtractive cancellation occurs during Bellman updates.
///
/// # Domain of Validity
/// Requires `1 <= n <= HELD_KARP_MAX_NODES`, `dist.len() == n * n` with finite nonnegative entries,
/// `tour_out.len() == n`, and `scratch` sized to at least [`tsp_held_karp_scratch_bytes`]`(n)`.
#[verified_engine::verified]
pub fn solve_tsp_held_karp_in_place(
    n: usize,
    dist: &[f64],
    tour_out: &mut [usize],
    scratch: &mut OrScratch,
) -> Result<f64, RoutingError> {
    validate_distance_matrix(n, dist, 1, HELD_KARP_MAX_NODES)?;
    if tour_out.len() != n {
        return Err(RoutingError::DimensionMismatch {
            expected: n,
            actual: tour_out.len(),
        });
    }
    if n == 1 {
        tour_out[0] = 0;
        return Ok(0.0);
    }
    if n == 2 {
        tour_out[0] = 0;
        tour_out[1] = 1;
        return Ok(dist[1] + dist[2]);
    }
    let m = n - 1;
    let cells = (1usize << m) * m;
    let mut cursor = scratch.cursor();
    let dp = cursor.alloc_slice::<f64>(cells)?;
    let parent = cursor.alloc_slice::<u32>(cells)?;
    held_karp_fill_table(n, dist, dp, parent);
    Ok(held_karp_reconstruct(n, dist, dp, parent, tour_out))
}

/// Solves the exact Traveling Salesman Problem via Held-Karp bitmask DP using preallocated `scratch`.
///
/// $$
/// C^\star = \min_{\pi \in S_{n-1}} \left(d_{0,\pi(1)} + \sum_{k=1}^{n-2} d_{\pi(k),\pi(k+1)} + d_{\pi(n-1),0}\right)
/// $$
///
/// Reference: Held & Karp (1962), DOI: `10.1137/0110015`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Delegates DP table construction to [`solve_tsp_held_karp_in_place`] inside `scratch` with exact nonnegative summation.
///
/// # Domain of Validity
/// Requires `1 <= n <= HELD_KARP_MAX_NODES`, `dist.len() == n * n` with finite nonnegative entries,
/// and `scratch` sized to at least [`tsp_held_karp_scratch_bytes`]`(n)`.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn solve_tsp_held_karp(
    n: usize,
    dist: &[f64],
    scratch: &mut OrScratch,
) -> Result<TspSolution, RoutingError> {
    let mut tour = vec![0usize; n];
    let total_cost = solve_tsp_held_karp_in_place(n, dist, &mut tour, scratch)?;
    Ok(TspSolution { tour, total_cost })
}

#[verified_engine::verified]
pub(crate) fn closed_tour_cost(n: usize, dist: &[f64], tour: &[usize]) -> f64 {
    if tour.len() <= 1 {
        return 0.0;
    }
    let mut total = 0.0;
    for k in 0..tour.len() {
        let u = tour[k];
        let v = tour[(k + 1) % tour.len()];
        total += dist[flatten_2d_index(v, u, n)];
    }
    total
}

#[verified_engine::verified]
fn two_opt_segment_delta(n: usize, dist: &[f64], tour: &[usize], i: usize, j: usize) -> f64 {
    let len = tour.len();
    let prev = tour[i - 1];
    let next = tour[(j + 1) % len];
    let mut old_cost = dist[prev * n + tour[i]] + dist[tour[j] * n + next];
    let mut new_cost = dist[prev * n + tour[j]] + dist[tour[i] * n + next];
    for k in i..j {
        old_cost += dist[tour[k] * n + tour[k + 1]];
        new_cost += dist[tour[k + 1] * n + tour[k]];
    }
    new_cost - old_cost
}

/// Improves a cyclic TSP tour in-place via deterministic first-improvement 2-opt edge exchanges.
///
/// $$
/// \Delta_{2\text{-opt}}(i, j) = \operatorname{cost}(\pi'_{i..j}) - \operatorname{cost}(\pi_{i..j}) < -\epsilon
/// $$
///
/// Reference: Croes (1958), DOI: `10.1287/opre.6.6.791`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Scale-relative strict improvement threshold guarantees monotonic descent and finite termination
/// with zero heap allocations.
///
/// # Domain of Validity
/// Requires `tour.len() == n`, valid vertex indices `< n`, and finite nonnegative `dist` of length `n * n`.
#[verified_engine::verified]
pub fn improve_tour_2opt_in_place(
    n: usize,
    dist: &[f64],
    tour: &mut [usize],
    max_passes: usize,
) -> Result<f64, RoutingError> {
    validate_distance_matrix(n, dist, 1, usize::MAX / 2)?;
    if tour.len() != n {
        return Err(RoutingError::DimensionMismatch {
            expected: n,
            actual: tour.len(),
        });
    }
    if tour.iter().any(|&v| v >= n) {
        return Err(RoutingError::Infeasible {
            reason: "tour contains out-of-range vertex index",
        });
    }
    if n <= 2 {
        return Ok(closed_tour_cost(n, dist, tour));
    }
    let mut tour_cost = closed_tour_cost(n, dist, tour);
    for _ in 0..max_passes {
        let mut improved = false;
        for i in 1..(n - 1) {
            for j in (i + 1)..n {
                if two_opt_segment_delta(n, dist, tour, i, j) < -rel_tol(tour_cost) {
                    tour[i..=j].reverse();
                    tour_cost = closed_tour_cost(n, dist, tour);
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
    Ok(tour_cost)
}
