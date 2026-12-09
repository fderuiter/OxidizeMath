#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use super::state::OrState;
use math_explorer::engine_opt::dp::HowardDpConfig;
use math_explorer::or::inventory::{
    compute_bullwhip_ratio, solve_eoq, solve_newsvendor_normal, solve_qr_policy,
    solve_ss_policy_mdp, solve_wagner_whitin, InventoryMdp,
};
use math_explorer::or::network::{
    solve_facility_location_1swap, solve_hungarian_assignment, solve_knapsack_01,
    solve_min_cost_flow, MinCostFlowArc,
};
use math_explorer::or::OrScratch;

#[derive(Default)]
pub struct InventoryCache {
    pub error: Option<String>,
    pub eoq_q: f64,
    pub eoq_cost: f64,
    pub qr_reorder_point: f64,
    pub qr_safety_stock: f64,
    pub ww_total_cost: f64,
    pub ss_reorder_s: Option<usize>,
    pub ss_order_up_to: Option<usize>,
    pub newsvendor_q: f64,
    pub newsvendor_fractile: f64,
    pub bullwhip_ratio: f64,
    pub eoq_curve: Vec<[f64; 2]>,
    pub ww_curve: Vec<[f64; 2]>,
}

#[derive(Default)]
pub struct NetworkCache {
    pub error: Option<String>,
    pub hungarian_cost: f64,
    pub mcf_total_flow: f64,
    pub mcf_total_cost: f64,
    pub mcf_arc_flows: Vec<(usize, usize, f64, f64, f64)>,
    pub knapsack_weight: usize,
    pub knapsack_value: f64,
    pub facility_open: Vec<bool>,
    pub facility_cost: f64,
    pub flow_bars: Vec<[f64; 2]>,
}

fn build_eoq_curve(state: &OrState, q_star: f64) -> Vec<[f64; 2]> {
    let q_min = (q_star * 0.35).max(5.0);
    let q_max = (q_star * 2.2).max(q_min + 10.0);
    (0..40)
        .map(|i| {
            let q = q_min + (q_max - q_min) * (i as f64) / 39.0;
            let cost = (state.demand_rate / q) * state.setup_cost + 0.5 * q * state.holding_cost;
            [q, cost]
        })
        .collect()
}

fn solve_stochastic_inventory(
    state: &OrState,
    monthly: f64,
    scratch: &mut OrScratch,
) -> (Option<usize>, Option<usize>, f64, f64, f64) {
    let demand_probs = [0.10, 0.25, 0.30, 0.20, 0.15];
    let mdp = InventoryMdp {
        max_inventory: state.mdp_max_inventory.clamp(4, 20),
        setup_cost: state.setup_cost * 0.25,
        unit_order_cost: 2.0,
        holding_cost: state.holding_cost,
        shortage_cost: state.shortage_cost,
        demand_probs: &demand_probs,
    };
    let dp_cfg = HowardDpConfig {
        gamma: 0.95,
        max_sweeps: 50,
        tolerance: 1e-7,
    };
    let ss = solve_ss_policy_mdp(&mdp, &dp_cfg, scratch).ok();
    let nv = solve_newsvendor_normal(
        monthly,
        state.lead_time_std.max(1.0),
        state.shortage_cost,
        state.holding_cost,
    )
    .ok();
    let bw = compute_bullwhip_ratio(state.lead_time, state.ar1_rho, state.moving_avg_window).ok();
    (
        ss.as_ref().and_then(|r| r.reorder_point_s),
        ss.as_ref().and_then(|r| r.order_up_to_s),
        nv.as_ref().map_or(f64::NAN, |r| r.optimal_quantity),
        nv.as_ref().map_or(f64::NAN, |r| r.critical_fractile),
        bw.as_ref().map_or(f64::NAN, |r| r.variance_ratio),
    )
}

fn compute_inventory_inner(
    state: &OrState,
    scratch: &mut OrScratch,
) -> Result<InventoryCache, String> {
    let eoq = solve_eoq(state.demand_rate, state.setup_cost, state.holding_cost)
        .map_err(|e| e.to_string())?;
    let lt_mean = (state.demand_rate / 365.0) * state.lead_time;
    let qr = solve_qr_policy(
        state.demand_rate,
        state.setup_cost,
        state.holding_cost,
        lt_mean,
        state.lead_time_std,
        state.service_level,
    )
    .map_err(|e| e.to_string())?;
    let monthly = state.demand_rate / 12.0;
    let demands = [
        monthly * 0.7,
        monthly * 1.1,
        monthly * 1.4,
        monthly * 0.9,
        monthly * 1.3,
        monthly * 0.8,
        monthly * 1.2,
        monthly * 1.0,
    ];
    let ww = solve_wagner_whitin(&demands, state.setup_cost, state.holding_cost, scratch)
        .map_err(|e| e.to_string())?;
    let (ss_reorder_s, ss_order_up_to, newsvendor_q, newsvendor_fractile, bullwhip_ratio) =
        solve_stochastic_inventory(state, monthly, scratch);
    let eoq_curve = build_eoq_curve(state, eoq.order_quantity);
    let ww_curve = ww
        .orders
        .iter()
        .enumerate()
        .map(|(t, &q)| [(t + 1) as f64, q])
        .collect();

    Ok(InventoryCache {
        error: None,
        eoq_q: eoq.order_quantity,
        eoq_cost: eoq.total_cost,
        qr_reorder_point: qr.reorder_point,
        qr_safety_stock: qr.safety_stock,
        ww_total_cost: ww.total_cost,
        ss_reorder_s,
        ss_order_up_to,
        newsvendor_q,
        newsvendor_fractile,
        bullwhip_ratio,
        eoq_curve,
        ww_curve,
    })
}

pub fn compute_inventory(state: &OrState, scratch: &mut OrScratch) -> InventoryCache {
    compute_inventory_inner(state, scratch).unwrap_or_else(|e| InventoryCache {
        error: Some(e),
        ..Default::default()
    })
}

fn solve_knapsack_and_facility(
    state: &OrState,
    scratch: &mut OrScratch,
) -> Result<(usize, f64, Vec<bool>, f64), String> {
    let weights = [2, 3, 4, 5, 7, 9];
    let values = [6.0, 10.0, 13.0, 18.0, 24.0, 31.0];
    let knap = solve_knapsack_01(&weights, &values, state.knapsack_capacity, scratch)
        .map_err(|e| e.to_string())?;
    let fs = state.facility_opening_scale;
    let open_costs = [18.0 * fs, 22.0 * fs, 15.0 * fs];
    let fac_assign = [
        4.0, 8.0, 11.0, 14.0, 9.0, 10.0, 3.0, 6.0, 8.0, 12.0, 13.0, 9.0, 4.0, 5.0, 3.0,
    ];
    let fac = solve_facility_location_1swap(&open_costs, &fac_assign, 5, scratch)
        .map_err(|e| e.to_string())?;
    Ok((
        knap.total_weight,
        knap.total_value,
        fac.open_facilities,
        fac.total_cost,
    ))
}

fn default_mcf_arcs() -> [MinCostFlowArc; 7] {
    [
        MinCostFlowArc {
            from: 0,
            to: 1,
            capacity: 14.0,
            unit_cost: 2.0,
        },
        MinCostFlowArc {
            from: 0,
            to: 2,
            capacity: 12.0,
            unit_cost: 4.0,
        },
        MinCostFlowArc {
            from: 1,
            to: 2,
            capacity: 8.0,
            unit_cost: 1.0,
        },
        MinCostFlowArc {
            from: 1,
            to: 3,
            capacity: 10.0,
            unit_cost: 5.0,
        },
        MinCostFlowArc {
            from: 2,
            to: 3,
            capacity: 14.0,
            unit_cost: 2.0,
        },
        MinCostFlowArc {
            from: 2,
            to: 4,
            capacity: 10.0,
            unit_cost: 6.0,
        },
        MinCostFlowArc {
            from: 3,
            to: 4,
            capacity: 18.0,
            unit_cost: 1.5,
        },
    ]
}

fn compute_network_inner(state: &OrState, scratch: &mut OrScratch) -> Result<NetworkCache, String> {
    let s = state.assignment_cost_scale;
    let base = [
        9.0, 2.0, 7.0, 8.0, 6.0, 4.0, 3.0, 7.0, 5.0, 8.0, 1.0, 8.0, 7.0, 6.0, 9.0, 4.0,
    ];
    let assign_costs: Vec<f64> = base.iter().map(|&c| c * s).collect();
    let hung =
        solve_hungarian_assignment(4, 4, &assign_costs, scratch).map_err(|e| e.to_string())?;
    let arcs = default_mcf_arcs();
    let mcf = solve_min_cost_flow(5, &arcs, 0, 4, state.network_target_flow, scratch)
        .map_err(|e| e.to_string())?;
    let mcf_arc_flows = arcs
        .iter()
        .zip(mcf.arc_flows.iter())
        .map(|(a, &f)| (a.from, a.to, f, a.capacity, a.unit_cost))
        .collect();
    let flow_bars = mcf
        .arc_flows
        .iter()
        .enumerate()
        .map(|(i, &f)| [(i + 1) as f64, f])
        .collect();
    let (knapsack_weight, knapsack_value, facility_open, facility_cost) =
        solve_knapsack_and_facility(state, scratch)?;

    Ok(NetworkCache {
        error: None,
        hungarian_cost: hung.total_cost,
        mcf_total_flow: mcf.total_flow,
        mcf_total_cost: mcf.total_cost,
        mcf_arc_flows,
        knapsack_weight,
        knapsack_value,
        facility_open,
        facility_cost,
        flow_bars,
    })
}

pub fn compute_network(state: &OrState, scratch: &mut OrScratch) -> NetworkCache {
    compute_network_inner(state, scratch).unwrap_or_else(|e| NetworkCache {
        error: Some(e),
        ..Default::default()
    })
}

// [cite:or]
