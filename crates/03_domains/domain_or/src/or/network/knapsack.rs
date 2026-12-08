// [cite:or]
//! Exact 0-1 knapsack dynamic programming solver over `OrScratch`.

use super::KnapsackSolution;
use crate::error::NetworkFlowError;
use crate::or::OrScratch;
use math_commons::math_kernel::types::flatten_2d_index;

#[verified_engine::verified]
fn validate_knapsack_inputs(
    weights: &[usize],
    values: &[f64],
    selected_out: &[u8],
) -> Result<(), NetworkFlowError> {
    if weights.len() != values.len() {
        return Err(NetworkFlowError::DimensionMismatch {
            expected: weights.len(),
            actual: values.len(),
        });
    }
    if selected_out.len() != weights.len() {
        return Err(NetworkFlowError::DimensionMismatch {
            expected: weights.len(),
            actual: selected_out.len(),
        });
    }
    for &v in values {
        if !v.is_finite() || v < 0.0 {
            return Err(NetworkFlowError::InvalidParameter {
                name: "values",
                value: v,
            });
        }
    }
    Ok(())
}

/// Solves the exact 0-1 knapsack problem via Bellman DP in `scratch` with zero heap allocations.
///
/// $$
/// V(i, w) = \max\bigl(V(i-1, w),\; v_i + V(i-1, w - w_i)\bigr), \qquad \sum_{i \in S} w_i \le W
/// $$
///
/// Reference: Martello & Toth (1990), *Knapsack Problems*; Kellerer, Pferschy & Pisinger (2004), DOI: `10.1007/978-3-540-24777-7`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Evaluates $O(n W)$ nonnegative additive Bellman updates inside `scratch` with exact
/// backtracking into `selected_out` (`1` if selected, `0` otherwise) and zero heap allocations.
///
/// # Domain of Validity
/// Requires `weights.len() == values.len() == selected_out.len()` and finite nonnegative `values`.
#[verified_engine::verified]
pub fn solve_knapsack_01_in_place(
    weights: &[usize],
    values: &[f64],
    capacity: usize,
    selected_out: &mut [u8],
    scratch: &mut OrScratch,
) -> Result<(f64, usize), NetworkFlowError> {
    validate_knapsack_inputs(weights, values, selected_out)?;
    selected_out.fill(0);
    let n = weights.len();
    if n == 0 || capacity == 0 {
        return Ok((0.0, 0));
    }
    let cols = capacity
        .checked_add(1)
        .ok_or(NetworkFlowError::DimensionMismatch {
            expected: usize::MAX,
            actual: capacity,
        })?;
    let keep_len = n
        .checked_mul(cols)
        .ok_or(NetworkFlowError::DimensionMismatch {
            expected: usize::MAX,
            actual: n,
        })?;
    let mut cursor = scratch.cursor();
    let dp = cursor.alloc_slice::<f64>(cols)?;
    let keep = cursor.alloc_slice::<u8>(keep_len)?;

    for i in 0..n {
        let wi = weights[i];
        let vi = values[i];
        if wi > capacity {
            continue;
        }
        for w in (wi..=capacity).rev() {
            let cand = dp[w - wi] + vi;
            if cand > dp[w] + 1e-12 {
                dp[w] = cand;
                keep[flatten_2d_index(w, i, cols)] = 1;
            }
        }
    }
    let best_value = dp[capacity];
    let mut rem = capacity;
    let mut total_weight = 0usize;
    for i in (0..n).rev() {
        if keep[flatten_2d_index(rem, i, cols)] != 0 {
            selected_out[i] = 1;
            rem -= weights[i];
            total_weight += weights[i];
        }
    }
    Ok((best_value, total_weight))
}

/// Solves the exact 0-1 knapsack problem via dynamic programming using `scratch`.
///
/// $$
/// \max_{x \in \{0,1\}^n} \sum_{i=1}^n v_i x_i \quad \text{s.t.} \quad \sum_{i=1}^n w_i x_i \le W
/// $$
///
/// Reference: Kellerer, Pferschy & Pisinger (2004), DOI: `10.1007/978-3-540-24777-7`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Delegates exact DP table evaluation and backtracking to [`solve_knapsack_01_in_place`].
///
/// # Domain of Validity
/// Requires `weights.len() == values.len()` and finite nonnegative `values`.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn solve_knapsack_01(
    weights: &[usize],
    values: &[f64],
    capacity: usize,
    scratch: &mut OrScratch,
) -> Result<KnapsackSolution, NetworkFlowError> {
    let mut mask = vec![0u8; weights.len()];
    let (total_value, total_weight) =
        solve_knapsack_01_in_place(weights, values, capacity, &mut mask, scratch)?;
    let selected_items = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| (m != 0).then_some(i))
        .collect();
    Ok(KnapsackSolution {
        selected_items,
        total_weight,
        total_value,
    })
}
