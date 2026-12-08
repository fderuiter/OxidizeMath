// [cite:or]
//! Uncapacitated facility location (UFL) via greedy seeding and 1-swap/add/drop local search.

use super::FacilityLocationSolution;
use crate::error::NetworkFlowError;
use crate::or::OrScratch;
use math_commons::math_kernel::types::flatten_2d_index;

#[verified_engine::verified]
fn validate_facility_inputs(
    opening_costs: &[f64],
    assignment_costs: &[f64],
    num_customers: usize,
    open_out: &[u8],
    assign_out: &[usize],
) -> Result<(), NetworkFlowError> {
    let m = opening_costs.len();
    if m == 0 || num_customers == 0 {
        return Err(NetworkFlowError::Infeasible {
            reason: "facility location requires at least one facility and one customer",
        });
    }
    let expected = m
        .checked_mul(num_customers)
        .ok_or(NetworkFlowError::DimensionMismatch {
            expected: usize::MAX,
            actual: assignment_costs.len(),
        })?;
    if assignment_costs.len() != expected {
        return Err(NetworkFlowError::DimensionMismatch {
            expected,
            actual: assignment_costs.len(),
        });
    }
    if open_out.len() != m {
        return Err(NetworkFlowError::DimensionMismatch {
            expected: m,
            actual: open_out.len(),
        });
    }
    if assign_out.len() != num_customers {
        return Err(NetworkFlowError::DimensionMismatch {
            expected: num_customers,
            actual: assign_out.len(),
        });
    }
    for &f in opening_costs {
        if !f.is_finite() || f < 0.0 {
            return Err(NetworkFlowError::InvalidParameter {
                name: "opening_costs",
                value: f,
            });
        }
    }
    for &c in assignment_costs {
        if !c.is_finite() || c < 0.0 {
            return Err(NetworkFlowError::InvalidParameter {
                name: "assignment_costs",
                value: c,
            });
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn evaluate_open_set(
    opening_costs: &[f64],
    assignment_costs: &[f64],
    num_customers: usize,
    open: &[u8],
    assign_out: &mut [usize],
) -> f64 {
    let m = opening_costs.len();
    let mut total = 0.0;
    for i in 0..m {
        if open[i] != 0 {
            total += opening_costs[i];
        }
    }
    for j in 0..num_customers {
        let mut best_c = f64::INFINITY;
        let mut best_i = 0usize;
        for i in 0..m {
            if open[i] != 0 {
                let c = assignment_costs[flatten_2d_index(j, i, num_customers)];
                if c < best_c {
                    best_c = c;
                    best_i = i;
                }
            }
        }
        assign_out[j] = best_i;
        total += best_c;
    }
    total
}

#[verified_engine::verified]
fn try_single_move(
    opening_costs: &[f64],
    assignment_costs: &[f64],
    num_customers: usize,
    open: &mut [u8],
    assign_tmp: &mut [usize],
    best_cost: &mut f64,
) -> bool {
    let m = opening_costs.len();
    let open_count = open.iter().filter(|&&x| x != 0).count();
    let mut improved = false;
    for i in 0..m {
        if open[i] == 0 {
            open[i] = 1;
            let c = evaluate_open_set(
                opening_costs,
                assignment_costs,
                num_customers,
                open,
                assign_tmp,
            );
            if c + 1e-12 < *best_cost {
                *best_cost = c;
                improved = true;
            } else {
                open[i] = 0;
            }
        } else if open_count > 1 {
            open[i] = 0;
            let c = evaluate_open_set(
                opening_costs,
                assignment_costs,
                num_customers,
                open,
                assign_tmp,
            );
            if c + 1e-12 < *best_cost {
                *best_cost = c;
                improved = true;
            } else {
                open[i] = 1;
            }
        }
    }
    improved
}

#[verified_engine::verified]
fn try_one_swap(
    opening_costs: &[f64],
    assignment_costs: &[f64],
    num_customers: usize,
    open: &mut [u8],
    assign_tmp: &mut [usize],
    best_cost: &mut f64,
) -> bool {
    let m = opening_costs.len();
    for i in 0..m {
        if open[i] == 0 {
            continue;
        }
        for k in 0..m {
            if open[k] != 0 {
                continue;
            }
            open[i] = 0;
            open[k] = 1;
            let c = evaluate_open_set(
                opening_costs,
                assignment_costs,
                num_customers,
                open,
                assign_tmp,
            );
            if c + 1e-12 < *best_cost {
                *best_cost = c;
                return true;
            }
            open[i] = 1;
            open[k] = 0;
        }
    }
    false
}

/// Solves Uncapacitated Facility Location via add/drop/1-swap local search in `scratch`.
///
/// $$
/// \min_{S \subseteq F,\; S \ne \emptyset} \left(\sum_{i \in S} f_i + \sum_{j \in C} \min_{i \in S} c_{ij}\right)
/// $$
///
/// Reference: Arya et al. (2004), DOI: `10.1137/S0097539702416402`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Single-facility add, drop, and 1-swap local search converges monotonically to a local optimum
/// (achieving a $(3 + \epsilon)$-approximation on metric instances) with zero heap allocations.
///
/// # Domain of Validity
/// Requires `opening_costs.len() >= 1`, `num_customers >= 1`, finite nonnegative costs,
/// `assignment_costs.len() == m * num_customers`, `open_out.len() == m`, and `assign_out.len() == num_customers`.
#[verified_engine::verified]
pub fn solve_facility_location_1swap_in_place(
    opening_costs: &[f64],
    assignment_costs: &[f64],
    num_customers: usize,
    open_out: &mut [u8],
    assign_out: &mut [usize],
    scratch: &mut OrScratch,
) -> Result<f64, NetworkFlowError> {
    validate_facility_inputs(
        opening_costs,
        assignment_costs,
        num_customers,
        open_out,
        assign_out,
    )?;
    let m = opening_costs.len();
    let mut cursor = scratch.cursor();
    let assign_tmp = cursor.alloc_slice::<usize>(num_customers)?;
    open_out.fill(0);

    let mut best_single = 0usize;
    let mut best_cost = f64::INFINITY;
    for i in 0..m {
        open_out[i] = 1;
        let c = evaluate_open_set(
            opening_costs,
            assignment_costs,
            num_customers,
            open_out,
            assign_tmp,
        );
        open_out[i] = 0;
        if c < best_cost {
            best_cost = c;
            best_single = i;
        }
    }
    open_out[best_single] = 1;

    for _ in 0..(m * 4 + 8) {
        let m1 = try_single_move(
            opening_costs,
            assignment_costs,
            num_customers,
            open_out,
            assign_tmp,
            &mut best_cost,
        );
        let m2 = try_one_swap(
            opening_costs,
            assignment_costs,
            num_customers,
            open_out,
            assign_tmp,
            &mut best_cost,
        );
        if !m1 && !m2 {
            break;
        }
    }
    Ok(evaluate_open_set(
        opening_costs,
        assignment_costs,
        num_customers,
        open_out,
        assign_out,
    ))
}

/// Solves Uncapacitated Facility Location via add/drop/1-swap local search using `scratch`.
///
/// $$
/// \min_{S \subseteq F,\; S \ne \emptyset} \left(\sum_{i \in S} f_i + \sum_{j \in C} \min_{i \in S} c_{ij}\right)
/// $$
///
/// Reference: Arya et al. (2004), DOI: `10.1137/S0097539702416402`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Delegates add/drop/1-swap search to [`solve_facility_location_1swap_in_place`] over `scratch`.
///
/// # Domain of Validity
/// Requires `opening_costs.len() >= 1`, `num_customers >= 1`, and finite nonnegative costs.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn solve_facility_location_1swap(
    opening_costs: &[f64],
    assignment_costs: &[f64],
    num_customers: usize,
    scratch: &mut OrScratch,
) -> Result<FacilityLocationSolution, NetworkFlowError> {
    let mut open_u8 = vec![0u8; opening_costs.len()];
    let mut customer_assignment = vec![0usize; num_customers];
    let total_cost = solve_facility_location_1swap_in_place(
        opening_costs,
        assignment_costs,
        num_customers,
        &mut open_u8,
        &mut customer_assignment,
        scratch,
    )?;
    Ok(FacilityLocationSolution {
        open_facilities: open_u8.into_iter().map(|v| v != 0).collect(),
        customer_assignment,
        total_cost,
    })
}
