//! Strict `VerifiedAllocator` zero-allocation proofs for all `domain_or` hot-loop solvers.

use domain_or::or::OrScratch;
use domain_or::or::inventory::{
    InventoryMdp, compute_bullwhip_ratio, solve_eoq, solve_newsvendor_empirical,
    solve_newsvendor_normal, solve_qr_policy, solve_ss_policy_mdp_in_place,
    solve_wagner_whitin_in_place,
};
use domain_or::or::network::{
    MinCostFlowArc, solve_facility_location_1swap_in_place, solve_hungarian_assignment_in_place,
    solve_knapsack_01_in_place, solve_min_cost_flow_in_place,
};
use domain_or::or::routing::{
    VrptwCustomer, improve_tour_2opt_in_place, solve_cvrp_savings_in_place,
    solve_tsp_held_karp_in_place, solve_vrptw_solomon_in_place,
};
use domain_or::or::scheduling::{
    FlowShopJob, JobShopOperation, solve_cpm_in_place, solve_job_shop_in_place,
    solve_johnson_flow_shop_in_place, solve_rcpsp_serial_in_place,
};
use engine_opt::dp::HowardDpConfig;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

fn run_routing_zero_alloc(scratch: &mut OrScratch) -> Result<f64, domain_or::error::OrDomainError> {
    let tsp_dist = [
        0.0, 10.0, 15.0, 20.0, 10.0, 0.0, 35.0, 25.0, 15.0, 35.0, 0.0, 30.0, 20.0, 25.0, 30.0, 0.0,
    ];
    let mut tour = [0usize; 4];
    let cvrp_demands = [0.0, 3.0, 4.0, 5.0];
    let mut routes_buf = [0usize; 16];
    let vrptw_custs = [
        VrptwCustomer {
            demand: 0.0,
            ready_time: 0.0,
            due_time: 100.0,
            service_time: 0.0,
        },
        VrptwCustomer {
            demand: 3.0,
            ready_time: 0.0,
            due_time: 60.0,
            service_time: 2.0,
        },
        VrptwCustomer {
            demand: 4.0,
            ready_time: 0.0,
            due_time: 70.0,
            service_time: 2.0,
        },
        VrptwCustomer {
            demand: 5.0,
            ready_time: 0.0,
            due_time: 80.0,
            service_time: 2.0,
        },
    ];
    let c1 = solve_tsp_held_karp_in_place(4, &tsp_dist, &mut tour, scratch)?;
    let c2 = improve_tour_2opt_in_place(4, &tsp_dist, &mut tour, 4)?;
    let s3 =
        solve_cvrp_savings_in_place(4, &tsp_dist, &cvrp_demands, 8.0, &mut routes_buf, scratch)?;
    let s4 = solve_vrptw_solomon_in_place(&vrptw_custs, &tsp_dist, 8.0, &mut routes_buf, scratch)?;
    Ok(c1 + c2 + s3.total_cost + s4.total_cost)
}

fn run_network_zero_alloc(scratch: &mut OrScratch) -> Result<f64, domain_or::error::OrDomainError> {
    let assign_costs = [4.0, 1.0, 3.0, 2.0, 0.0, 5.0, 3.0, 2.0, 2.0];
    let mut assign_out = [0usize; 3];
    let arcs = [
        MinCostFlowArc {
            from: 0,
            to: 1,
            capacity: 2.0,
            unit_cost: 1.0,
        },
        MinCostFlowArc {
            from: 1,
            to: 2,
            capacity: 2.0,
            unit_cost: 2.0,
        },
    ];
    let mut mcf_flows = [0.0; 2];
    let kp_weights = [2usize, 3, 4];
    let kp_values = [3.0, 4.0, 5.0];
    let mut kp_sel = [0u8; 3];
    let fl_open_c = [5.0, 6.0];
    let fl_assign_c = [1.0, 2.0, 3.0, 1.0];
    let mut fl_open_out = [0u8; 2];
    let mut fl_assign_out = [0usize; 2];

    let c5 = solve_hungarian_assignment_in_place(3, 3, &assign_costs, &mut assign_out, scratch)?;
    let s6 = solve_min_cost_flow_in_place(3, &arcs, 0, 2, 2.0, &mut mcf_flows, scratch)?;
    let (v7, _) = solve_knapsack_01_in_place(&kp_weights, &kp_values, 5, &mut kp_sel, scratch)?;
    let c8 = solve_facility_location_1swap_in_place(
        &fl_open_c,
        &fl_assign_c,
        2,
        &mut fl_open_out,
        &mut fl_assign_out,
        scratch,
    )?;
    Ok(c5 + s6.total_cost + v7 + c8)
}

fn run_scheduling_zero_alloc(
    scratch: &mut OrScratch,
) -> Result<f64, domain_or::error::OrDomainError> {
    let fs_jobs = [
        FlowShopJob {
            machine1: 3.0,
            machine2: 6.0,
        },
        FlowShopJob {
            machine1: 5.0,
            machine2: 2.0,
        },
        FlowShopJob {
            machine1: 1.0,
            machine2: 4.0,
        },
    ];
    let mut fs_order = [0usize; 3];
    let cpm_durs = [2.0, 5.0, 2.0, 3.0];
    let cpm_prec = [(0, 1), (0, 2), (1, 3), (2, 3)];
    let mut cpm_es = [0.0; 4];
    let mut cpm_ls = [0.0; 4];
    let js_ops = [
        JobShopOperation {
            machine: 0,
            duration: 3.0,
        },
        JobShopOperation {
            machine: 1,
            duration: 2.0,
        },
        JobShopOperation {
            machine: 1,
            duration: 2.0,
        },
        JobShopOperation {
            machine: 0,
            duration: 3.0,
        },
    ];
    let mut js_starts = [0.0; 4];
    let mut rcpsp_starts = [0usize; 2];

    let c9 = solve_johnson_flow_shop_in_place(&fs_jobs, &mut fs_order, scratch)?;
    let c10 = solve_cpm_in_place(&cpm_durs, &cpm_prec, &mut cpm_es, &mut cpm_ls, scratch)?;
    let c11 = solve_job_shop_in_place(2, 2, &js_ops, &mut js_starts, scratch)?;
    let c12 = solve_rcpsp_serial_in_place(&[3, 3], &[], &[2, 2], &[2], &mut rcpsp_starts, scratch)?;
    Ok(c9 + c10 + c11 + (c12 as f64))
}

fn run_inventory_zero_alloc(
    scratch: &mut OrScratch,
) -> Result<f64, domain_or::error::OrDomainError> {
    let ww_demands = [20.0, 50.0, 10.0, 50.0];
    let mut ww_orders = [0.0; 4];
    let mdp = InventoryMdp {
        max_inventory: 6,
        setup_cost: 5.0,
        unit_order_cost: 1.0,
        holding_cost: 1.0,
        shortage_cost: 10.0,
        demand_probs: &[0.2, 0.5, 0.3],
    };
    let dp_cfg = HowardDpConfig::default();
    let mut mdp_vals = [0.0; 7];
    let mut mdp_pol = [0usize; 7];
    let emp_samples = [10.0, 20.0, 30.0, 40.0];

    let e13 = solve_eoq(1000.0, 50.0, 2.0)?;
    let q14 = solve_qr_policy(1000.0, 50.0, 2.0, 40.0, 10.0, 0.95)?;
    let c15 = solve_wagner_whitin_in_place(&ww_demands, 100.0, 1.0, &mut ww_orders, scratch)?;
    let s16 = solve_ss_policy_mdp_in_place(&mdp, &dp_cfg, &mut mdp_vals, &mut mdp_pol, scratch)?;
    let n17 = solve_newsvendor_normal(100.0, 20.0, 3.0, 1.0)?;
    let n18 = solve_newsvendor_empirical(&emp_samples, 3.0, 1.0, scratch)?;
    let b19 = compute_bullwhip_ratio(2.0, 0.0, 4)?;
    Ok(e13.total_cost
        + q14.reorder_point
        + c15
        + (s16.dp_stats.sweeps as f64)
        + n17.optimal_quantity
        + n18.optimal_quantity
        + b19.variance_ratio)
}

#[test]
fn test_all_hot_or_solvers_zero_heap_allocations() {
    let mut scratch = OrScratch::with_capacity(128 * 1024);
    let (res, metrics) = VerifiedEngine::run_verified(|| {
        let a = run_routing_zero_alloc(&mut scratch)?;
        let b = run_network_zero_alloc(&mut scratch)?;
        let c = run_scheduling_zero_alloc(&mut scratch)?;
        let d = run_inventory_zero_alloc(&mut scratch)?;
        Ok::<f64, domain_or::error::OrDomainError>(a + b + c + d)
    });

    assert!(
        res.is_ok(),
        "All zero-alloc OR solvers should succeed: {res:?}"
    );
    assert_eq!(
        metrics.heap_allocations, 0,
        "Expected 0 heap allocations across all OR hot loops, got {}",
        metrics.heap_allocations
    );
    assert_eq!(
        metrics.allocated_bytes, 0,
        "Expected 0 heap bytes across all OR hot loops, got {}",
        metrics.allocated_bytes
    );
}
