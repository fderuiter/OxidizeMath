// [cite:or]
//! Exact $O(n^3)$ Hungarian (Kuhn-Munkres / Jonker-Volgenant) linear assignment solver.

use super::AssignmentSolution;
use crate::error::NetworkFlowError;
use crate::or::OrScratch;
use math_commons::math_kernel::types::flatten_2d_index;

#[verified_engine::verified]
fn validate_assignment_matrix(
    rows: usize,
    cols: usize,
    costs: &[f64],
    assignment_out: &[usize],
) -> Result<(), NetworkFlowError> {
    if rows == 0 || cols == 0 || rows > cols {
        return Err(NetworkFlowError::Infeasible {
            reason: "requires 1 <= rows <= cols for complete row assignment",
        });
    }
    let expected = rows
        .checked_mul(cols)
        .ok_or(NetworkFlowError::DimensionMismatch {
            expected: usize::MAX,
            actual: costs.len(),
        })?;
    if costs.len() != expected {
        return Err(NetworkFlowError::DimensionMismatch {
            expected,
            actual: costs.len(),
        });
    }
    if assignment_out.len() != rows {
        return Err(NetworkFlowError::DimensionMismatch {
            expected: rows,
            actual: assignment_out.len(),
        });
    }
    for &c in costs {
        if !c.is_finite() {
            return Err(NetworkFlowError::InvalidParameter {
                name: "costs",
                value: c,
            });
        }
    }
    Ok(())
}

struct HungarianState<'a> {
    u: &'a mut [f64],
    v: &'a mut [f64],
    p: &'a mut [usize],
    way: &'a mut [usize],
    minv: &'a mut [f64],
    used: &'a mut [u8],
}

#[verified_engine::verified]
fn hungarian_update_potentials(
    cols: usize,
    delta: f64,
    st: &mut HungarianState<'_>,
) -> Result<(), NetworkFlowError> {
    for j in 0..=cols {
        if st.used[j] != 0 {
            st.u[st.p[j]] += delta;
            st.v[j] -= delta;
            if !st.u[st.p[j]].is_finite() || !st.v[j].is_finite() {
                return Err(NetworkFlowError::InvalidParameter {
                    name: "costs",
                    value: delta,
                });
            }
        } else {
            st.minv[j] -= delta;
            if !st.minv[j].is_finite() {
                return Err(NetworkFlowError::InvalidParameter {
                    name: "costs",
                    value: st.minv[j],
                });
            }
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn hungarian_augment_row(
    row: usize,
    cols: usize,
    costs: &[f64],
    st: &mut HungarianState<'_>,
) -> Result<(), NetworkFlowError> {
    st.p[0] = row;
    let mut j0 = 0usize;
    st.minv.fill(f64::INFINITY);
    st.used.fill(0);
    loop {
        st.used[j0] = 1;
        let i0 = st.p[j0];
        let mut delta = f64::INFINITY;
        let mut j1 = 0usize;
        for j in 1..=cols {
            if st.used[j] != 0 {
                continue;
            }
            let cur = costs[(i0 - 1) * cols + (j - 1)] - st.u[i0] - st.v[j];
            if !cur.is_finite() {
                return Err(NetworkFlowError::InvalidParameter {
                    name: "costs",
                    value: cur,
                });
            }
            if cur < st.minv[j] {
                st.minv[j] = cur;
                st.way[j] = j0;
            }
            if st.minv[j] < delta {
                delta = st.minv[j];
                j1 = j;
            }
        }
        if !delta.is_finite() || j1 == 0 {
            return Err(NetworkFlowError::InvalidParameter {
                name: "costs",
                value: delta,
            });
        }
        hungarian_update_potentials(cols, delta, st)?;
        j0 = j1;
        if st.p[j0] == 0 {
            break;
        }
    }
    loop {
        let j1 = st.way[j0];
        st.p[j0] = st.p[j1];
        j0 = j1;
        if j0 == 0 {
            break;
        }
    }
    Ok(())
}

/// Solves the minimum-cost linear assignment problem via the $O(n^2 m)$ Hungarian algorithm in `scratch`.
///
/// $$
/// \min_{x \in \{0,1\}^{n \times m}} \sum_{i=1}^{n} \sum_{j=1}^{m} c_{ij} x_{ij}
/// \quad \text{s.t.} \quad \sum_{j=1}^{m} x_{ij} = 1,\ \sum_{i=1}^{n} x_{ij} \le 1
/// $$
///
/// Reference: Kuhn (1955), DOI: `10.1002/nav.3800020109`; Munkres (1957), DOI: `10.1137/0105003`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Dual potential updates maintain complementary slackness $u_i + v_j \le c_{ij}$ across all
/// augmenting-path iterations with zero heap allocations inside `scratch`.
///
/// # Domain of Validity
/// Requires `1 <= rows <= cols`, `costs.len() == rows * cols` with finite entries, and `assignment_out.len() == rows`.
#[verified_engine::verified]
pub fn solve_hungarian_assignment_in_place(
    rows: usize,
    cols: usize,
    costs: &[f64],
    assignment_out: &mut [usize],
    scratch: &mut OrScratch,
) -> Result<f64, NetworkFlowError> {
    validate_assignment_matrix(rows, cols, costs, assignment_out)?;
    let mut cursor = scratch.cursor();
    let mut st = HungarianState {
        u: cursor.alloc_slice::<f64>(rows + 1)?,
        v: cursor.alloc_slice::<f64>(cols + 1)?,
        p: cursor.alloc_slice::<usize>(cols + 1)?,
        way: cursor.alloc_slice::<usize>(cols + 1)?,
        minv: cursor.alloc_slice::<f64>(cols + 1)?,
        used: cursor.alloc_slice::<u8>(cols + 1)?,
    };

    for row in 1..=rows {
        hungarian_augment_row(row, cols, costs, &mut st)?;
    }
    let mut total_cost = 0.0;
    for (j, &row_1based) in st.p.iter().enumerate().take(cols + 1).skip(1) {
        if row_1based > 0 {
            let r = row_1based - 1;
            let c = j - 1;
            assignment_out[r] = c;
            total_cost += costs[flatten_2d_index(c, r, cols)];
        }
    }
    Ok(total_cost)
}

/// Solves the minimum-cost linear assignment problem via the Hungarian algorithm using `scratch`.
///
/// $$
/// \min_{\sigma: \{0,\dots,n-1\} \hookrightarrow \{0,\dots,m-1\}} \sum_{i=0}^{n-1} c_{i,\sigma(i)}
/// $$
///
/// Reference: Kuhn (1955), DOI: `10.1002/nav.3800020109`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Delegates exact dual potential updates to [`solve_hungarian_assignment_in_place`] over `scratch`.
///
/// # Domain of Validity
/// Requires `1 <= rows <= cols` and finite `costs` of length `rows * cols`.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn solve_hungarian_assignment(
    rows: usize,
    cols: usize,
    costs: &[f64],
    scratch: &mut OrScratch,
) -> Result<AssignmentSolution, NetworkFlowError> {
    let mut assignment = vec![0usize; rows];
    let total_cost =
        solve_hungarian_assignment_in_place(rows, cols, costs, &mut assignment, scratch)?;
    Ok(AssignmentSolution {
        assignment,
        total_cost,
    })
}
