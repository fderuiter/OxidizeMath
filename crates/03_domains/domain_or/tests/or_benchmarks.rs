//! Exact optimality and invariant benchmark tests for `domain_or`.

use approx::assert_relative_eq;
use domain_or::error::{
    InventoryError, NetworkFlowError, OrDomainError, RoutingError, SchedulingError,
};
use domain_or::or::OrScratch;
use domain_or::or::inventory::{
    InventoryMdp, compute_bullwhip_ratio, compute_multi_echelon_bullwhip, solve_eoq,
    solve_newsvendor_empirical, solve_newsvendor_normal, solve_qr_policy, solve_ss_policy_mdp,
    solve_wagner_whitin,
};
use domain_or::or::network::{
    MinCostFlowArc, solve_facility_location_1swap, solve_hungarian_assignment, solve_knapsack_01,
    solve_min_cost_flow,
};
use domain_or::or::routing::{
    VrptwCustomer, improve_tour_2opt_in_place, solve_cvrp_savings, solve_tsp_held_karp,
    solve_vrptw_solomon,
};
use domain_or::or::scheduling::{
    FlowShopJob, JobShopOperation, solve_cpm, solve_job_shop, solve_johnson_flow_shop,
    solve_rcpsp_serial,
};
use engine_opt::dp::HowardDpConfig;
use math_diagnostics::Diagnostic;

#[test]
#[verified_engine::verified]
fn test_held_karp_tsp_exact_optima_and_2opt() {
    let mut scratch = OrScratch::with_capacity(64 * 1024);
    // Classic 4-city symmetric TSP benchmark: optimal tour 0 -> 1 -> 3 -> 2 -> 0 (10+25+30+15 = 80)
    let dist = [
        0.0, 10.0, 15.0, 20.0, 10.0, 0.0, 35.0, 25.0, 15.0, 35.0, 0.0, 30.0, 20.0, 25.0, 30.0, 0.0,
    ];
    let sol = solve_tsp_held_karp(4, &dist, &mut scratch).unwrap();
    assert_relative_eq!(sol.total_cost, 80.0, epsilon = 1e-12);
    assert_eq!(sol.tour.len(), 4);
    assert_eq!(sol.tour[0], 0);

    // 2-opt improves a suboptimal crossing tour on a unit square to perimeter 4.0
    let sq = [
        0.0,
        1.0,
        2.0_f64.sqrt(),
        1.0,
        1.0,
        0.0,
        1.0,
        2.0_f64.sqrt(),
        2.0_f64.sqrt(),
        1.0,
        0.0,
        1.0,
        1.0,
        2.0_f64.sqrt(),
        1.0,
        0.0,
    ];
    let mut crossing = [0usize, 2, 1, 3];
    let improved = improve_tour_2opt_in_place(4, &sq, &mut crossing, 10).unwrap();
    assert_relative_eq!(improved, 4.0, epsilon = 1e-12);
}

#[test]
#[verified_engine::verified]
fn test_cvrp_savings_and_vrptw_solomon_feasibility() {
    let mut scratch = OrScratch::with_capacity(64 * 1024);
    // Depot at (0,0), 4 customers in two symmetric clusters
    let coords: [(f64, f64); 5] = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (-1.0, 0.0), (-2.0, 0.0)];
    let n = coords.len();
    let mut dist = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let dx = coords[i].0 - coords[j].0;
            let dy = coords[i].1 - coords[j].1;
            dist[math_commons::math_kernel::types::flatten_2d_index(j, i, n)] =
                (dx * dx + dy * dy).sqrt();
        }
    }
    let demands = [0.0, 5.0, 5.0, 5.0, 5.0];
    let cvrp = solve_cvrp_savings(n, &dist, &demands, 10.0, &mut scratch).unwrap();
    assert_eq!(cvrp.routes.len(), 2);
    assert_relative_eq!(cvrp.total_cost, 8.0, epsilon = 1e-12);
    for route in &cvrp.routes {
        let load: f64 = route.iter().map(|&c| demands[c]).sum();
        assert!(load <= 10.0 + 1e-12);
    }

    let customers = [
        VrptwCustomer {
            demand: 0.0,
            ready_time: 0.0,
            due_time: 50.0,
            service_time: 0.0,
        },
        VrptwCustomer {
            demand: 5.0,
            ready_time: 0.0,
            due_time: 10.0,
            service_time: 1.0,
        },
        VrptwCustomer {
            demand: 5.0,
            ready_time: 2.0,
            due_time: 15.0,
            service_time: 1.0,
        },
        VrptwCustomer {
            demand: 5.0,
            ready_time: 0.0,
            due_time: 10.0,
            service_time: 1.0,
        },
        VrptwCustomer {
            demand: 5.0,
            ready_time: 2.0,
            due_time: 15.0,
            service_time: 1.0,
        },
    ];
    let vrptw = solve_vrptw_solomon(&customers, &dist, 10.0, &mut scratch).unwrap();
    let visited_count: usize = vrptw.routes.iter().map(Vec::len).sum();
    assert_eq!(visited_count, 4);
    assert!(vrptw.total_cost <= 12.0 + 1e-12);
}

#[test]
#[verified_engine::verified]
fn test_network_assignment_mcf_knapsack_and_facility() {
    let mut scratch = OrScratch::with_capacity(64 * 1024);

    // 1. Hungarian assignment exact optimum
    let costs = [
        9.0, 2.0, 7.0, 8.0, 6.0, 4.0, 3.0, 7.0, 5.0, 8.0, 1.0, 8.0, 7.0, 6.0, 9.0, 4.0,
    ];
    let assign = solve_hungarian_assignment(4, 4, &costs, &mut scratch).unwrap();
    // Optimal: (0,1)=2, (1,0)=6, (2,2)=1, (3,3)=4 -> total 13
    assert_relative_eq!(assign.total_cost, 13.0, epsilon = 1e-12);
    assert_eq!(assign.assignment, vec![1, 0, 2, 3]);

    // 2. Min-cost flow: 4-node diamond, two paths (0->1->3 cost 3 cap 2; 0->2->3 cost 5 cap 3)
    let arcs = [
        MinCostFlowArc {
            from: 0,
            to: 1,
            capacity: 2.0,
            unit_cost: 1.0,
        },
        MinCostFlowArc {
            from: 1,
            to: 3,
            capacity: 2.0,
            unit_cost: 2.0,
        },
        MinCostFlowArc {
            from: 0,
            to: 2,
            capacity: 3.0,
            unit_cost: 2.0,
        },
        MinCostFlowArc {
            from: 2,
            to: 3,
            capacity: 3.0,
            unit_cost: 3.0,
        },
        MinCostFlowArc {
            from: 1,
            to: 2,
            capacity: 1.0,
            unit_cost: 1.0,
        },
    ];
    let mcf = solve_min_cost_flow(4, &arcs, 0, 3, 4.0, &mut scratch).unwrap();
    assert_relative_eq!(mcf.total_flow, 4.0, epsilon = 1e-12);
    // 2 units via 0->1->3 (cost 6) + 2 units via 0->2->3 (cost 10) = 16
    assert_relative_eq!(mcf.total_cost, 16.0, epsilon = 1e-12);

    // 3. Exact 0-1 Knapsack
    let weights = [2, 3, 4, 5];
    let values = [3.0, 4.0, 5.0, 6.0];
    let kp = solve_knapsack_01(&weights, &values, 5, &mut scratch).unwrap();
    assert_relative_eq!(kp.total_value, 7.0, epsilon = 1e-12);
    assert_eq!(kp.total_weight, 5);
    assert_eq!(kp.selected_items, vec![0, 1]);

    // 4. 1-swap facility location
    let opening = [10.0, 10.0, 100.0];
    let assign_c = [
        1.0, 2.0, 20.0, 20.0, 20.0, 20.0, 1.0, 2.0, 5.0, 5.0, 5.0, 5.0,
    ];
    let ufl = solve_facility_location_1swap(&opening, &assign_c, 4, &mut scratch).unwrap();
    assert_eq!(ufl.open_facilities, vec![true, true, false]);
    assert_relative_eq!(ufl.total_cost, 26.0, epsilon = 1e-12);
}

#[test]
#[verified_engine::verified]
fn test_scheduling_johnson_cpm_job_shop_and_rcpsp() {
    let mut scratch = OrScratch::with_capacity(64 * 1024);

    // 1. Johnson's rule exact benchmark
    let jobs = [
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
        FlowShopJob {
            machine1: 6.0,
            machine2: 7.0,
        },
    ];
    let fs = solve_johnson_flow_shop(&jobs, &mut scratch).unwrap();
    // Optimal order: job 2 (1,4), job 0 (3,6), job 3 (6,7), job 1 (5,2) -> M1: 1,4,10,15; M2: 5,11,18,20
    assert_relative_eq!(fs.makespan, 20.0, epsilon = 1e-12);
    assert_eq!(fs.order, vec![2, 0, 3, 1]);

    // 2. Topological CPM diamond: 0(2) -> 1(5) -> 3(3) [len 10], 0(2) -> 2(2) -> 3(3) [len 7]
    let cpm = solve_cpm(
        &[2.0, 5.0, 2.0, 3.0],
        &[(0, 1), (0, 2), (1, 3), (2, 3)],
        &mut scratch,
    )
    .unwrap();
    assert_relative_eq!(cpm.makespan, 10.0, epsilon = 1e-12);
    assert_eq!(cpm.is_critical, vec![true, true, false, true]);
    assert_relative_eq!(cpm.total_slack[2], 3.0, epsilon = 1e-12);

    // Cycle detection
    let cyc = solve_cpm(&[1.0, 1.0], &[(0, 1), (1, 0)], &mut scratch);
    assert!(matches!(cyc, Err(SchedulingError::CyclicPrecedence)));

    // 3. Disjunctive Job-Shop (2x2)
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
    let js = solve_job_shop(2, 2, &js_ops, &mut scratch).unwrap();
    assert_relative_eq!(js.makespan, 6.0, epsilon = 1e-12);

    // 4. Serial RCPSP: two parallel tasks of duration 3 each requiring 2 units, capacity = 2 -> makespan 6
    let rcpsp = solve_rcpsp_serial(&[3, 3], &[], &[2, 2], &[2], &mut scratch).unwrap();
    assert_eq!(rcpsp.makespan, 6);
    assert_eq!(rcpsp.start_times, vec![0, 3]);
}

#[test]
#[verified_engine::verified]
fn test_inventory_eoq_qr_wagner_whitin_mdp_newsvendor_bullwhip() {
    let mut scratch = OrScratch::with_capacity(64 * 1024);

    // 1. EOQ
    let eoq = solve_eoq(1000.0, 50.0, 2.0).unwrap();
    assert_relative_eq!(eoq.order_quantity, 50_000.0_f64.sqrt(), epsilon = 1e-10);
    assert_relative_eq!(eoq.total_cost, 200_000.0_f64.sqrt(), epsilon = 1e-10);

    // 2. (Q, R) policy at 95% service level (z ≈ 1.64485362695)
    let qr = solve_qr_policy(1000.0, 50.0, 2.0, 40.0, 10.0, 0.95).unwrap();
    assert_relative_eq!(qr.z_score, 1.644_853_626_951_472_2, epsilon = 1e-7);
    assert_relative_eq!(qr.reorder_point, 40.0 + 10.0 * qr.z_score, epsilon = 1e-12);

    // 3. Wagner-Whitin exact optimum: demands [20, 50, 10, 50], K=100, h=1
    // Order 80 at t=0 (100 + 50*1 + 10*2 = 170), order 50 at t=3 (100) -> total 270
    let ww = solve_wagner_whitin(&[20.0, 50.0, 10.0, 50.0], 100.0, 1.0, &mut scratch).unwrap();
    assert_relative_eq!(ww.total_cost, 270.0, epsilon = 1e-12);
    assert_eq!(ww.orders, vec![80.0, 0.0, 0.0, 50.0]);

    // 4. DiscreteMdp (s, S) infinite-horizon policy via engine_opt::dp
    let mdp = InventoryMdp {
        max_inventory: 8,
        setup_cost: 6.0,
        unit_order_cost: 1.0,
        holding_cost: 1.0,
        shortage_cost: 12.0,
        demand_probs: &[0.1, 0.3, 0.4, 0.2],
    };
    let cfg = HowardDpConfig {
        gamma: 0.95,
        max_sweeps: 32,
        tolerance: 1e-10,
    };
    let ss = solve_ss_policy_mdp(&mdp, &cfg, &mut scratch).unwrap();
    assert!(ss.dp_stats.converged);
    assert!(ss.reorder_point_s.is_some());
    assert!(ss.order_up_to_s.is_some());
    assert!(ss.reorder_point_s.unwrap() < ss.order_up_to_s.unwrap());

    // 5. Critical-fractile Newsvendor (Normal & Empirical)
    let nv = solve_newsvendor_normal(100.0, 20.0, 3.0, 1.0).unwrap();
    assert_relative_eq!(nv.critical_fractile, 0.75, epsilon = 1e-12);
    assert_relative_eq!(
        nv.optimal_quantity,
        100.0 + 20.0 * 0.674_489_750_196_081_7,
        epsilon = 1e-6
    );

    let emp =
        solve_newsvendor_empirical(&[10.0, 20.0, 30.0, 40.0], 3.0, 1.0, &mut scratch).unwrap();
    assert_relative_eq!(emp.optimal_quantity, 30.0, epsilon = 1e-12);

    // 6. Bullwhip amplification ratios
    let bw = compute_bullwhip_ratio(2.0, 0.0, 4).unwrap();
    assert_relative_eq!(bw.variance_ratio, 2.5, epsilon = 1e-12);
    let chain = compute_multi_echelon_bullwhip(&[2.0, 2.0], 0.0, 4).unwrap();
    assert_relative_eq!(chain, 6.25, epsilon = 1e-12);
}

#[test]
fn test_error_diagnostics_and_umbrella_conversions() {
    let r_err: OrDomainError = RoutingError::Infeasible { reason: "cap" }.into();
    let n_err: OrDomainError = NetworkFlowError::Infeasible { reason: "neg" }.into();
    let s_err: OrDomainError = SchedulingError::CyclicPrecedence.into();
    let i_err: OrDomainError = InventoryError::InvalidParameter {
        name: "h",
        value: -1.0,
    }
    .into();
    assert_eq!(r_err.severity(), math_diagnostics::Severity::Error);
    assert_eq!(n_err.severity(), math_diagnostics::Severity::Error);
    assert_eq!(s_err.severity(), math_diagnostics::Severity::Error);
    assert_eq!(i_err.severity(), math_diagnostics::Severity::Error);
}
