//! Regression tests for targeted validation guards and exact numeric fixes in `domain_or`.

use approx::assert_relative_eq;
use domain_or::error::{InventoryError, NetworkFlowError, SchedulingError};
use domain_or::or::OrScratch;
use domain_or::or::inventory::solve_newsvendor_normal;
use domain_or::or::network::{solve_hungarian_assignment_in_place, solve_knapsack_01_in_place};
use domain_or::or::routing::solve_cvrp_savings_in_place;
use domain_or::or::scheduling::{
    JobShopOperation, solve_job_shop_in_place, solve_rcpsp_serial_in_place,
};
use math_commons::math_kernel::types::flatten_2d_index;

#[test]
#[verified_engine::verified]
fn test_job_shop_rejects_uneven_machine_counts() {
    let mut scratch = OrScratch::with_capacity(64 * 1024);
    let uneven_ops = [
        JobShopOperation {
            machine: 0,
            duration: 2.0,
        },
        JobShopOperation {
            machine: 0,
            duration: 3.0,
        },
        JobShopOperation {
            machine: 0,
            duration: 1.0,
        },
        JobShopOperation {
            machine: 1,
            duration: 4.0,
        },
    ];
    let mut starts = [0.0; 4];
    let res = solve_job_shop_in_place(2, 2, &uneven_ops, &mut starts, &mut scratch);
    assert!(matches!(res, Err(SchedulingError::Infeasible { .. })));
}

#[test]
#[verified_engine::verified]
fn test_rcpsp_checked_horizon_and_resource_arithmetic() {
    let mut scratch = OrScratch::with_capacity(64 * 1024);
    let mut starts = [0usize; 2];

    // Overflowing sum of durations must return DimensionMismatch instead of panicking or wrapping.
    let overflow_res = solve_rcpsp_serial_in_place(
        &[usize::MAX, 1],
        &[],
        &[1, 1],
        &[1],
        &mut starts,
        &mut scratch,
    );
    assert!(matches!(
        overflow_res,
        Err(SchedulingError::DimensionMismatch { .. })
    ));

    // Near-usize::MAX demands and capacity must compare without overflowing usage + demand.
    let cap = usize::MAX - 1;
    let dem = usize::MAX - 2;
    let res =
        solve_rcpsp_serial_in_place(&[2, 2], &[], &[dem, dem], &[cap], &mut starts, &mut scratch)
            .unwrap();
    assert_eq!(res, 4);
    assert_eq!(starts, [0, 2]);
}

#[test]
#[verified_engine::verified]
fn test_hungarian_assignment_terminates_on_extreme_costs() {
    let mut scratch = OrScratch::with_capacity(64 * 1024);
    let costs = [f64::MAX, -f64::MAX, -f64::MAX, f64::MAX];
    let mut assignment = [0usize; 2];
    let res = solve_hungarian_assignment_in_place(2, 2, &costs, &mut assignment, &mut scratch);
    assert!(matches!(
        res,
        Err(NetworkFlowError::InvalidParameter { .. })
    ));
}

#[test]
#[verified_engine::verified]
fn test_knapsack_zero_capacity_and_sub_1e12_values() {
    let mut scratch = OrScratch::with_capacity(64 * 1024);
    let weights = [0usize, 1, 0, 0];
    let values = [1e-15, 10.0, 2e-15, 0.0];
    let mut selected = [0u8; 4];

    let (val, wt) =
        solve_knapsack_01_in_place(&weights, &values, 0, &mut selected, &mut scratch).unwrap();
    assert_eq!(wt, 0);
    assert_relative_eq!(val, 3e-15, epsilon = 1e-27);
    assert_eq!(selected, [1, 0, 1, 0]);
}

#[test]
#[verified_engine::verified]
fn test_cvrp_asymmetric_directed_savings_ranking() {
    let mut scratch = OrScratch::with_capacity(64 * 1024);
    let n = 5usize;
    let mut dist = [200.0; 25];
    for i in 0..n {
        dist[flatten_2d_index(i, i, n)] = 0.0;
    }
    // Directed depot arcs and inter-customer arcs:
    // True s(1->2) = d(1->0) + d(0->2) - d(1->2) = 100 + 100 - 1 = 199 (best merge).
    // True s(3->4) = 50 + 50 - 50 = 50; true s(3->1) = 50 + 1 - 1 = 50.
    // Swapped depot formula wrongly scored s(3->1) = 50 + 100 - 1 = 149 > s(1->2) = 1.
    dist[flatten_2d_index(1, 0, n)] = 1.0;
    dist[flatten_2d_index(0, 1, n)] = 100.0;
    dist[flatten_2d_index(2, 0, n)] = 100.0;
    dist[flatten_2d_index(0, 2, n)] = 1.0;
    dist[flatten_2d_index(2, 1, n)] = 1.0;
    dist[flatten_2d_index(3, 0, n)] = 50.0;
    dist[flatten_2d_index(0, 3, n)] = 50.0;
    dist[flatten_2d_index(4, 0, n)] = 50.0;
    dist[flatten_2d_index(0, 4, n)] = 50.0;
    dist[flatten_2d_index(3, 1, n)] = 100.0;
    dist[flatten_2d_index(1, 3, n)] = 1.0;
    dist[flatten_2d_index(4, 3, n)] = 50.0;
    dist[flatten_2d_index(3, 4, n)] = 50.0;

    let demands = [0.0, 5.0, 5.0, 5.0, 5.0];
    let mut routes_out = [0usize; 16];
    let summary =
        solve_cvrp_savings_in_place(n, &dist, &demands, 10.0, &mut routes_out, &mut scratch)
            .unwrap();
    assert_eq!(summary.num_routes, 2);
    assert_relative_eq!(summary.total_cost, 153.0, epsilon = 1e-12);
}

#[test]
#[verified_engine::verified]
fn test_newsvendor_normal_extreme_cost_ratios_never_return_nan() {
    // Equal f64::MAX costs: scaled fractile is exact 0.5, no overflow or NaN.
    let res_zero_std = solve_newsvendor_normal(100.0, 0.0, f64::MAX, f64::MAX).unwrap();
    assert_relative_eq!(res_zero_std.critical_fractile, 0.5, epsilon = 1e-15);
    assert_relative_eq!(res_zero_std.optimal_quantity, 100.0, epsilon = 1e-12);
    assert_eq!(res_zero_std.expected_cost, 0.0);

    let res_unit_std = solve_newsvendor_normal(100.0, 1.0, f64::MAX, f64::MAX).unwrap();
    assert_relative_eq!(res_unit_std.critical_fractile, 0.5, epsilon = 1e-15);
    assert!(res_unit_std.expected_cost.is_finite());

    // Overflowing expected_cost must return InvalidParameter rather than Inf or NaN.
    let res_overflow = solve_newsvendor_normal(100.0, 10.0, f64::MAX, f64::MAX);
    assert!(matches!(
        res_overflow,
        Err(InventoryError::InvalidParameter { .. })
    ));

    // Extreme ratios that round fractile to 0.0 or 1.0 must return InvalidParameter, never NaN.
    let res_low = solve_newsvendor_normal(100.0, 10.0, f64::MIN_POSITIVE, f64::MAX);
    assert!(matches!(
        res_low,
        Err(InventoryError::InvalidParameter { .. })
    ));
    let res_high = solve_newsvendor_normal(100.0, 10.0, f64::MAX, f64::MIN_POSITIVE);
    assert!(matches!(
        res_high,
        Err(InventoryError::InvalidParameter { .. })
    ));
}
