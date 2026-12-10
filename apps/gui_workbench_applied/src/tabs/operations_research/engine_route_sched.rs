#![cfg_attr(any(), verified(opt_out = "infrastructure"))]

use super::state::OrState;
use oxidizemath::or::routing::{
    improve_tour_2opt_in_place, solve_cvrp_savings, solve_tsp_held_karp, solve_vrptw_solomon,
    VrptwCustomer, HELD_KARP_MAX_NODES,
};
use oxidizemath::or::scheduling::{
    solve_cpm, solve_job_shop, solve_johnson_flow_shop, solve_rcpsp_serial, FlowShopJob,
    JobShopOperation,
};
use oxidizemath::or::OrScratch;

#[derive(Default)]
/// `RoutingCache` (a struct).
pub struct RoutingCache {
    /// `error` (a struct field).
    pub error: Option<String>,
    /// `coords` (a struct field).
    pub coords: Vec<[f64; 2]>,
    /// `tsp_cost` (a struct field).
    pub tsp_cost: f64,
    /// `two_opt_cost` (a struct field).
    pub two_opt_cost: f64,
    /// `cvrp_routes` (a struct field).
    pub cvrp_routes: Vec<Vec<usize>>,
    /// `cvrp_cost` (a struct field).
    pub cvrp_cost: f64,
    /// `vrptw_routes` (a struct field).
    pub vrptw_routes: Vec<Vec<usize>>,
    /// `vrptw_cost` (a struct field).
    pub vrptw_cost: f64,
    /// `tsp_polyline` (a struct field).
    pub tsp_polyline: Vec<[f64; 2]>,
    /// `cvrp_polylines` (a struct field).
    pub cvrp_polylines: Vec<Vec<[f64; 2]>>,
}

#[derive(Clone)]
/// `ScheduledTaskRow` (a struct).
pub struct ScheduledTaskRow {
    /// `name` (a struct field).
    pub name: String,
    /// `duration` (a struct field).
    pub duration: f64,
    /// `es` (a struct field).
    pub es: f64,
    /// `ef` (a struct field).
    pub ef: f64,
    /// `lf` (a struct field).
    pub lf: f64,
    /// `slack` (a struct field).
    pub slack: f64,
    /// `is_critical` (a struct field).
    pub is_critical: bool,
    /// `rcpsp_start` (a struct field).
    pub rcpsp_start: usize,
}

#[derive(Default)]
/// `SchedulingCache` (a struct).
pub struct SchedulingCache {
    /// `error` (a struct field).
    pub error: Option<String>,
    /// `tasks` (a struct field).
    pub tasks: Vec<ScheduledTaskRow>,
    /// `cpm_makespan` (a struct field).
    pub cpm_makespan: f64,
    /// `critical_count` (a struct field).
    pub critical_count: usize,
    /// `max_slack` (a struct field).
    pub max_slack: f64,
    /// `johnson_makespan` (a struct field).
    pub johnson_makespan: f64,
    /// `job_shop_makespan` (a struct field).
    pub job_shop_makespan: f64,
    /// `rcpsp_makespan` (a struct field).
    pub rcpsp_makespan: usize,
    /// `gantt_points` (a struct field).
    pub gantt_points: Vec<[f64; 2]>,
}

fn generate_node_coords(n: usize, seed: u64) -> Vec<[f64; 2]> {
    let mut coords = Vec::with_capacity(n);
    coords.push([0.0, 0.0]);
    let mut x = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    for i in 1..n {
        let angle = std::f64::consts::TAU * (i as f64) / ((n - 1).max(1) as f64);
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
        let r = 8.0 + ((x >> 33) % 100) as f64 * 0.08;
        coords.push([r * angle.cos(), r * angle.sin()]);
    }
    coords
}

fn build_distance_matrix(coords: &[[f64; 2]]) -> Vec<f64> {
    let n = coords.len();
    let mut dist = Vec::with_capacity(n * n);
    for a in coords {
        for b in coords {
            let dx = a[0] - b[0];
            let dy = a[1] - b[1];
            dist.push(dx.hypot(dy));
        }
    }
    dist
}

fn route_to_polyline(coords: &[[f64; 2]], route: &[usize]) -> Vec<[f64; 2]> {
    let mut pts = Vec::with_capacity(route.len() + 2);
    pts.push(coords[0]);
    for &idx in route {
        if let Some(&c) = coords.get(idx) {
            pts.push(c);
        }
    }
    pts.push(coords[0]);
    pts
}

fn build_vrptw_customers(demands: &[f64], tw_slack: f64) -> Vec<VrptwCustomer> {
    demands
        .iter()
        .enumerate()
        .map(|(i, &demand)| {
            if i == 0 {
                VrptwCustomer {
                    demand: 0.0,
                    ready_time: 0.0,
                    due_time: 400.0,
                    service_time: 0.0,
                }
            } else {
                let ready = (i as f64 - 1.0) * 6.0;
                VrptwCustomer {
                    demand,
                    ready_time: ready,
                    due_time: ready + tw_slack + 60.0,
                    service_time: 2.0,
                }
            }
        })
        .collect()
}

fn compute_routing_inner(state: &OrState, scratch: &mut OrScratch) -> Result<RoutingCache, String> {
    if state.routing_nodes > HELD_KARP_MAX_NODES {
        return Err(format!(
            "Node count {} exceeds HELD_KARP_MAX_NODES ({HELD_KARP_MAX_NODES})",
            state.routing_nodes
        ));
    }
    let n = state.routing_nodes.clamp(3, HELD_KARP_MAX_NODES);
    let coords = generate_node_coords(n, state.routing_seed);
    let dist = build_distance_matrix(&coords);
    let tsp = solve_tsp_held_karp(n, &dist, scratch).map_err(|e| e.to_string())?;
    let mut heur_tour: Vec<usize> = (0..n).collect();
    let two_opt_cost =
        improve_tour_2opt_in_place(n, &dist, &mut heur_tour, 20).unwrap_or(tsp.total_cost);
    let demands: Vec<f64> = (0..n)
        .map(|i| {
            if i == 0 {
                0.0
            } else {
                4.0 + ((i * 3) % 7) as f64
            }
        })
        .collect();
    let cap = state.vehicle_capacity.max(10.0);
    let cvrp = solve_cvrp_savings(n, &dist, &demands, cap, scratch).map_err(|e| e.to_string())?;
    let customers = build_vrptw_customers(&demands, state.tw_slack);
    let vrptw = solve_vrptw_solomon(&customers, &dist, cap, scratch).ok();
    let mut tsp_polyline: Vec<[f64; 2]> = tsp.tour.iter().map(|&i| coords[i]).collect();
    if let Some(&first) = tsp_polyline.first() {
        tsp_polyline.push(first);
    }
    let cvrp_polylines = cvrp
        .routes
        .iter()
        .map(|r| route_to_polyline(&coords, r))
        .collect();

    Ok(RoutingCache {
        error: None,
        coords,
        tsp_cost: tsp.total_cost,
        two_opt_cost,
        cvrp_routes: cvrp.routes,
        cvrp_cost: cvrp.total_cost,
        vrptw_routes: vrptw.as_ref().map_or_else(Vec::new, |v| v.routes.clone()),
        vrptw_cost: vrptw.as_ref().map_or(f64::NAN, |v| v.total_cost),
        tsp_polyline,
        cvrp_polylines,
    })
}

/// `compute_routing` (a function).
pub fn compute_routing(state: &OrState, scratch: &mut OrScratch) -> RoutingCache {
    compute_routing_inner(state, scratch).unwrap_or_else(|e| RoutingCache {
        error: Some(e),
        ..Default::default()
    })
}

const TASK_NAMES: [&str; 12] = [
    "Site Prep",
    "Foundation",
    "Structural Frame",
    "MEP Rough-In",
    "Interior Finishes",
    "Final Inspection",
    "Roofing",
    "Facade Glazing",
    "HVAC Testing",
    "Commissioning",
    "Landscaping",
    "Handover",
];

fn build_project_dag(n: usize, scale: f64) -> (Vec<f64>, Vec<(usize, usize)>, Vec<usize>) {
    let base_dur = [3.0, 4.0, 5.0, 3.0, 3.0, 6.0, 4.0, 3.0, 2.0, 3.0, 2.0, 2.0];
    let base_res = [2, 2, 3, 2, 2, 1, 2, 2, 1, 2, 1, 1];
    let durations: Vec<f64> = (0..n).map(|i| (base_dur[i] * scale).max(1.0)).collect();
    let demands: Vec<usize> = (0..n).map(|i| base_res[i]).collect();
    let mut prec = Vec::new();
    if n >= 2 {
        prec.push((0, 1));
    }
    if n >= 3 {
        prec.push((1, 2));
    }
    if n >= 4 {
        prec.push((1, 3));
    }
    if n >= 5 {
        prec.push((3, 4));
    }
    if n >= 6 {
        prec.push((2, 5));
        prec.push((4, 5));
    }
    for i in 6..n {
        prec.push((i - 2, i));
    }
    (durations, prec, demands)
}

fn solve_shop_variants(durations: &[f64], scratch: &mut OrScratch) -> (f64, f64) {
    let n = durations.len();
    let flow_jobs: Vec<FlowShopJob> = durations
        .iter()
        .enumerate()
        .map(|(i, &d)| FlowShopJob {
            machine1: d,
            machine2: (d * 0.75 + ((i % 3) as f64) + 1.0).max(1.0),
        })
        .collect();
    let johnson_mk = solve_johnson_flow_shop(&flow_jobs, scratch).map_or(f64::NAN, |j| j.makespan);

    let js_jobs = n.min(4);
    let js_machines = 3;
    let mut js_ops = Vec::with_capacity(js_jobs * js_machines);
    for j in 0..js_jobs {
        for k in 0..js_machines {
            js_ops.push(JobShopOperation {
                machine: (j + k) % js_machines,
                duration: durations[(j + k) % n],
            });
        }
    }
    let job_shop_mk =
        solve_job_shop(js_jobs, js_machines, &js_ops, scratch).map_or(f64::NAN, |j| j.makespan);
    (johnson_mk, job_shop_mk)
}

/// `compute_scheduling` (a function).
pub fn compute_scheduling(state: &OrState, scratch: &mut OrScratch) -> SchedulingCache {
    let n = state.job_count.clamp(3, 12);
    let (durations, precedences, demands) = build_project_dag(n, state.duration_scale);
    let cpm = match solve_cpm(&durations, &precedences, scratch) {
        Ok(res) => res,
        Err(e) => {
            return SchedulingCache {
                error: Some(e.to_string()),
                ..Default::default()
            }
        }
    };
    let int_durs: Vec<usize> = durations
        .iter()
        .map(|&d| d.round().max(1.0) as usize)
        .collect();
    let cap = state.resource_capacity.max(3);
    let rcpsp = solve_rcpsp_serial(&int_durs, &precedences, &demands, &[cap], scratch).ok();
    let (johnson_makespan, job_shop_makespan) = solve_shop_variants(&durations, scratch);

    let mut tasks = Vec::with_capacity(n);
    let mut critical_count = 0;
    let mut max_slack = 0.0_f64;
    let mut gantt_points = Vec::with_capacity(n);
    for i in 0..n {
        if cpm.is_critical[i] {
            critical_count += 1;
        }
        max_slack = max_slack.max(cpm.total_slack[i]);
        gantt_points.push([cpm.earliest_start[i], cpm.earliest_finish[i]]);
        tasks.push(ScheduledTaskRow {
            name: TASK_NAMES[i].to_string(),
            duration: durations[i],
            es: cpm.earliest_start[i],
            ef: cpm.earliest_finish[i],
            lf: cpm.latest_finish[i],
            slack: cpm.total_slack[i],
            is_critical: cpm.is_critical[i],
            rcpsp_start: rcpsp.as_ref().map_or(0, |r| r.start_times[i]),
        });
    }

    SchedulingCache {
        error: None,
        tasks,
        cpm_makespan: cpm.makespan,
        critical_count,
        max_slack,
        johnson_makespan,
        job_shop_makespan,
        rcpsp_makespan: rcpsp.as_ref().map_or(0, |r| r.makespan),
        gantt_points,
    }
}

// [cite:or]
