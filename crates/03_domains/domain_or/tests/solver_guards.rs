//! Regression tests for targeted validation guards and exact numeric fixes in `domain_or`.

use approx::assert_relative_eq;
use core::f64::consts::{FRAC_1_SQRT_2, SQRT_2};
use domain_or::error::{InventoryError, NetworkFlowError, SchedulingError};
use domain_or::or::OrScratch;
use domain_or::or::inventory::{solve_eoq, solve_newsvendor_normal, solve_qr_policy};
use domain_or::or::network::{
    MinCostFlowArc, solve_hungarian_assignment_in_place, solve_knapsack_01_in_place,
    solve_min_cost_flow_in_place,
};
use domain_or::or::routing::{
    VrptwCustomer, improve_tour_2opt_in_place, solve_cvrp_savings_in_place,
    solve_vrptw_solomon_in_place,
};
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

#[test]
#[verified_engine::verified]
fn test_job_shop_large_and_micro_scale_durations() {
    let mut scratch = OrScratch::with_capacity(64 * 1024);
    let mut starts = [0.0; 4];

    // Cumulative duration overflow must return InvalidParameter without panicking.
    let big = f64::MAX / 2.0;
    let overflow_ops = [
        JobShopOperation {
            machine: 0,
            duration: big,
        },
        JobShopOperation {
            machine: 1,
            duration: big,
        },
        JobShopOperation {
            machine: 1,
            duration: big,
        },
        JobShopOperation {
            machine: 0,
            duration: big,
        },
    ];
    let err = solve_job_shop_in_place(2, 2, &overflow_ops, &mut starts, &mut scratch);
    assert!(matches!(err, Err(SchedulingError::InvalidParameter { .. })));

    // Representable large durations whose sum fits in f64 must succeed cleanly.
    let large_ops = [
        JobShopOperation {
            machine: 0,
            duration: big,
        },
        JobShopOperation {
            machine: 1,
            duration: 0.0,
        },
        JobShopOperation {
            machine: 1,
            duration: 0.0,
        },
        JobShopOperation {
            machine: 0,
            duration: big,
        },
    ];
    let cmax = solve_job_shop_in_place(2, 2, &large_ops, &mut starts, &mut scratch).unwrap();
    assert!(cmax.is_finite());
    assert_relative_eq!(cmax, f64::MAX, max_relative = 1e-12);

    // Micro-scale durations (1e-15) must dispatch and evaluate accurately.
    let micro_ops = [
        JobShopOperation {
            machine: 0,
            duration: 3e-15,
        },
        JobShopOperation {
            machine: 1,
            duration: 2e-15,
        },
        JobShopOperation {
            machine: 1,
            duration: 2e-15,
        },
        JobShopOperation {
            machine: 0,
            duration: 3e-15,
        },
    ];
    let micro_cmax = solve_job_shop_in_place(2, 2, &micro_ops, &mut starts, &mut scratch).unwrap();
    assert_relative_eq!(micro_cmax, 6e-15, epsilon = 1e-27);
}

#[test]
#[verified_engine::verified]
fn test_cvrp_asymmetric_merge_rejects_cost_increasing_reversal() {
    let mut scratch = OrScratch::with_capacity(64 * 1024);
    let n = 4usize;
    let mut dist = [100.0; 16];
    for i in 0..n {
        dist[flatten_2d_index(i, i, n)] = 0.0;
    }
    // High savings for 1 -> 2 forms route [1, 2] with cost d(0->1)+d(1->2)+d(2->0) = 10+1+10 = 21.
    // Reversing [1, 2] to [2, 1] incurs d(2->1) = 10_000.
    // Savings s(1->3) = d(1->0)+d(0->3)-d(1->3) = 50+50-1 = 99 > 0, which would reverse [1, 2].
    dist[flatten_2d_index(1, 0, n)] = 10.0;
    dist[flatten_2d_index(0, 1, n)] = 50.0;
    dist[flatten_2d_index(2, 0, n)] = 10.0;
    dist[flatten_2d_index(0, 2, n)] = 10.0;
    dist[flatten_2d_index(3, 0, n)] = 50.0;
    dist[flatten_2d_index(0, 3, n)] = 10.0;
    dist[flatten_2d_index(2, 1, n)] = 1.0;
    dist[flatten_2d_index(1, 2, n)] = 10_000.0;
    dist[flatten_2d_index(3, 1, n)] = 1.0;
    dist[flatten_2d_index(3, 2, n)] = 100.0;

    let demands = [0.0, 1.0, 1.0, 1.0];
    let mut routes_out = [0usize; 12];
    let summary =
        solve_cvrp_savings_in_place(n, &dist, &demands, 10.0, &mut routes_out, &mut scratch)
            .unwrap();
    // Separate routes [1, 2] (cost 21) and [3] (cost 60) total 81; reversal would cost > 10_000.
    assert!(
        summary.total_cost <= 81.0 + 1e-9,
        "Asymmetric reversal must not increase total cost: got {}",
        summary.total_cost
    );
}

#[test]
#[verified_engine::verified]
fn test_tsp_2opt_improves_3node_asymmetric_and_micro_scale_tours() {
    let dist = [0.0, 10.0, 1.0, 1.0, 0.0, 10.0, 10.0, 1.0, 0.0];
    let mut tour = [0, 1, 2];
    let cost = improve_tour_2opt_in_place(3, &dist, &mut tour, 4).unwrap();
    assert_eq!(tour, [0, 2, 1]);
    assert_relative_eq!(cost, 3.0, epsilon = 1e-12);

    let scale = 1e-15;
    let mut micro_dist = [0.0; 9];
    for (dst, &src) in micro_dist.iter_mut().zip(dist.iter()) {
        *dst = src * scale;
    }
    let mut micro_tour = [0, 1, 2];
    let micro_cost = improve_tour_2opt_in_place(3, &micro_dist, &mut micro_tour, 4).unwrap();
    assert_eq!(micro_tour, [0, 2, 1]);
    assert_relative_eq!(micro_cost, 3.0 * scale, epsilon = 1e-27);
}

#[test]
#[verified_engine::verified]
fn test_routing_micro_scale_capacity_enforcement() {
    let mut scratch = OrScratch::with_capacity(64 * 1024);
    let dist = [0.0, 1.0, 1.0, 1.0, 0.0, 0.1, 1.0, 0.1, 0.0];
    let cap = 1e-13;
    let demands = [0.0, cap, cap];
    let mut routes_out = [0usize; 8];

    let cvrp = solve_cvrp_savings_in_place(3, &dist, &demands, cap, &mut routes_out, &mut scratch)
        .unwrap();
    assert_eq!(cvrp.num_routes, 2);

    let customers = [
        VrptwCustomer {
            demand: 0.0,
            ready_time: 0.0,
            due_time: 100.0,
            service_time: 0.0,
        },
        VrptwCustomer {
            demand: cap,
            ready_time: 0.0,
            due_time: 50.0,
            service_time: 0.0,
        },
        VrptwCustomer {
            demand: cap,
            ready_time: 0.0,
            due_time: 50.0,
            service_time: 0.0,
        },
    ];
    let vrptw = solve_vrptw_solomon_in_place(&customers, &dist, cap, &mut routes_out, &mut scratch)
        .unwrap();
    assert_eq!(vrptw.num_routes, 2);
}

#[test]
#[verified_engine::verified]
fn test_min_cost_flow_micro_scale_routes_full_flow() {
    let mut scratch = OrScratch::with_capacity(64 * 1024);
    let s = 1e-14;
    let arcs = [
        MinCostFlowArc {
            from: 0,
            to: 1,
            capacity: s,
            unit_cost: s,
        },
        MinCostFlowArc {
            from: 1,
            to: 2,
            capacity: s,
            unit_cost: s,
        },
        MinCostFlowArc {
            from: 0,
            to: 2,
            capacity: s,
            unit_cost: 5.0 * s,
        },
    ];
    let mut flows = [0.0; 3];
    let summary =
        solve_min_cost_flow_in_place(3, &arcs, 0, 2, s, &mut flows, &mut scratch).unwrap();
    assert_relative_eq!(summary.total_flow, s, max_relative = 1e-12);
    assert_relative_eq!(summary.total_cost, 2.0 * s * s, max_relative = 1e-12);
    assert_relative_eq!(flows[0], s, max_relative = 1e-12);
    assert_relative_eq!(flows[1], s, max_relative = 1e-12);
    assert_eq!(flows[2], 0.0);
}

#[test]
#[verified_engine::verified]
fn test_eoq_and_qr_policy_extreme_scales_and_overflow_guard() {
    let big = solve_eoq(1e200, 1e200, 1e100).unwrap();
    assert_relative_eq!(big.order_quantity, SQRT_2 * 1e150, max_relative = 1e-12);
    assert_relative_eq!(big.total_cost, SQRT_2 * 1e250, max_relative = 1e-12);
    assert_relative_eq!(big.cycle_time, SQRT_2 * 1e-50, max_relative = 1e-12);
    assert_relative_eq!(
        big.orders_per_period,
        FRAC_1_SQRT_2 * 1e50,
        max_relative = 1e-12
    );

    let qr_big = solve_qr_policy(1e200, 1e200, 1e100, 1e100, 1e90, 0.95).unwrap();
    assert!(qr_big.order_quantity.is_finite() && qr_big.reorder_point.is_finite());

    let tiny = solve_eoq(1e-200, 1e-200, 1e-100).unwrap();
    assert_relative_eq!(tiny.order_quantity, SQRT_2 * 1e-150, max_relative = 1e-12);
    assert_relative_eq!(tiny.total_cost, SQRT_2 * 1e-250, max_relative = 1e-12);
    assert_relative_eq!(tiny.cycle_time, SQRT_2 * 1e50, max_relative = 1e-12);
    assert_relative_eq!(
        tiny.orders_per_period,
        FRAC_1_SQRT_2 * 1e-50,
        max_relative = 1e-12
    );

    let qr_tiny = solve_qr_policy(1e-200, 1e-200, 1e-100, 1e-100, 1e-110, 0.95).unwrap();
    assert!(qr_tiny.order_quantity.is_finite() && qr_tiny.reorder_point.is_finite());

    // True total_cost = sqrt(2) * 1e450 exceeds f64::MAX -> must return InvalidParameter.
    let overflow = solve_eoq(1e300, 1e300, 1e300);
    assert!(matches!(
        overflow,
        Err(InventoryError::InvalidParameter { .. })
    ));
}
