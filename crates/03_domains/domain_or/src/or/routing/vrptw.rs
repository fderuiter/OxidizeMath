// [cite:or]
//! Solomon I1 insertion heuristic for the Vehicle Routing Problem with Time Windows (VRPTW).

use super::{VrptwSolution, validate_distance_matrix};
use crate::error::RoutingError;
use crate::or::OrScratch;
use crate::or::numerics::rel_tol;
use math_commons::math_kernel::types::flatten_2d_index;

/// Customer (or depot at index `0`) specification for VRPTW.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VrptwCustomer {
    /// Nonnegative demand quantity (`0.0` for depot).
    pub demand: f64,
    /// Earliest service start time $e_i$.
    pub ready_time: f64,
    /// Latest service start time $l_i \ge e_i$.
    pub due_time: f64,
    /// Service duration $s_i \ge 0$ (`0.0` for depot).
    pub service_time: f64,
}

/// Zero-allocation summary returned by [`solve_vrptw_solomon_in_place`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VrptwSummary {
    /// Total travel distance/cost across all feasible routes.
    pub total_cost: f64,
    /// Number of vehicle routes constructed.
    pub num_routes: usize,
    /// Number of entries written into the flat `0`-delimited `routes_out` buffer.
    pub written_len: usize,
}

#[inline]
#[verified_engine::verified]
fn time_tol(c: VrptwCustomer) -> f64 {
    rel_tol(c.due_time.abs().max(c.ready_time.abs()))
}

#[verified_engine::verified]
fn validate_vrptw_inputs(
    customers: &[VrptwCustomer],
    dist: &[f64],
    capacity: f64,
) -> Result<(), RoutingError> {
    let n = customers.len();
    validate_distance_matrix(n, dist, 1, usize::MAX / 2)?;
    if !capacity.is_finite() || capacity <= 0.0 {
        return Err(RoutingError::InvalidParameter {
            name: "vehicle_capacity",
            value: capacity,
        });
    }
    for (idx, c) in customers.iter().enumerate() {
        if !c.demand.is_finite() || c.demand < 0.0 {
            return Err(RoutingError::InvalidParameter {
                name: "demand",
                value: c.demand,
            });
        }
        if !c.ready_time.is_finite()
            || !c.due_time.is_finite()
            || !c.service_time.is_finite()
            || c.service_time < 0.0
            || c.ready_time > c.due_time
        {
            return Err(RoutingError::InvalidParameter {
                name: "time_window",
                value: c.due_time - c.ready_time,
            });
        }
        if idx > 0 {
            if c.demand > capacity {
                return Err(RoutingError::Infeasible {
                    reason: "customer demand exceeds vehicle capacity",
                });
            }
            let earliest_arr = (customers[0].ready_time + dist[idx]).max(c.ready_time);
            let return_time = earliest_arr + c.service_time + dist[idx * n];
            if earliest_arr - c.due_time > time_tol(*c)
                || return_time - customers[0].due_time > time_tol(customers[0])
            {
                return Err(RoutingError::Infeasible {
                    reason: "customer time window unreachable from depot",
                });
            }
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn evaluate_insertion(
    customers: &[VrptwCustomer],
    dist: &[f64],
    route: &[usize],
    begin_times: &[f64],
    pos: usize,
    cand: usize,
) -> Option<f64> {
    let n = customers.len();
    let prev = if pos == 0 { 0 } else { route[pos - 1] };
    let prev_depart = if pos == 0 {
        customers[0].ready_time
    } else {
        begin_times[pos - 1] + customers[prev].service_time
    };
    let arr_cand = prev_depart + dist[flatten_2d_index(cand, prev, n)];
    let start_cand = arr_cand.max(customers[cand].ready_time);
    if start_cand - customers[cand].due_time > time_tol(customers[cand]) {
        return None;
    }
    let mut curr_node = cand;
    let mut curr_depart = start_cand + customers[cand].service_time;
    let mut next_push = 0.0;
    for idx in pos..route.len() {
        let nxt = route[idx];
        let start_nxt = (curr_depart + dist[flatten_2d_index(nxt, curr_node, n)])
            .max(customers[nxt].ready_time);
        if start_nxt - customers[nxt].due_time > time_tol(customers[nxt]) {
            return None;
        }
        if idx == pos {
            next_push = start_nxt - begin_times[idx];
        }
        curr_node = nxt;
        curr_depart = start_nxt + customers[nxt].service_time;
    }
    if curr_depart + dist[curr_node * n] - customers[0].due_time > time_tol(customers[0]) {
        return None;
    }
    let next = if pos == route.len() { 0 } else { route[pos] };
    let c11 = dist[flatten_2d_index(cand, prev, n)] + dist[flatten_2d_index(next, cand, n)]
        - dist[flatten_2d_index(next, prev, n)];
    Some(0.5 * c11 + 0.5 * next_push)
}

#[verified_engine::verified]
fn recompute_schedule(
    customers: &[VrptwCustomer],
    dist: &[f64],
    route: &[usize],
    begin_times: &mut [f64],
) -> f64 {
    let n = customers.len();
    let mut prev = 0usize;
    let mut depart = customers[0].ready_time;
    let mut cost = 0.0;
    for (idx, &node) in route.iter().enumerate() {
        let travel = dist[flatten_2d_index(node, prev, n)];
        cost += travel;
        let start = (depart + travel).max(customers[node].ready_time);
        begin_times[idx] = start;
        depart = start + customers[node].service_time;
        prev = node;
    }
    cost + dist[prev * n]
}

#[verified_engine::verified]
fn select_seed_customer(customers: &[VrptwCustomer], visited: &[u8]) -> Option<usize> {
    let mut best = None;
    let mut best_due = f64::INFINITY;
    for (i, c) in customers.iter().enumerate().skip(1) {
        if visited[i] == 0 && c.due_time < best_due {
            best_due = c.due_time;
            best = Some(i);
        }
    }
    best
}

/// Solves VRPTW via Solomon's I1 sequential insertion heuristic in `scratch` with zero heap allocations.
///
/// $$
/// c_1(i, u, j) = \alpha_1 (d_{iu} + d_{uj} - \mu d_{ij}) + \alpha_2 (b_{ju} - b_j), \qquad
/// c_2(u) = \lambda d_{0u} - \min_{p} c_1(i_p, u, j_p)
/// $$
///
/// Reference: Solomon (1987), DOI: `10.1287/opre.35.2.254`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Enforces exact capacity and $[e_i, l_i]$ time-window feasibility (including depot return $l_0$)
/// on every candidate insertion with zero heap allocations.
///
/// # Domain of Validity
/// Requires `customers.len() >= 1`, `dist.len() == n * n`, `vehicle_capacity > 0`,
/// valid `[ready_time, due_time]` windows reachable from depot `0`, and `routes_out.len() >= 2 * (n - 1)`.
#[verified_engine::verified]
pub fn solve_vrptw_solomon_in_place(
    customers: &[VrptwCustomer],
    dist: &[f64],
    vehicle_capacity: f64,
    routes_out: &mut [usize],
    scratch: &mut OrScratch,
) -> Result<VrptwSummary, RoutingError> {
    validate_vrptw_inputs(customers, dist, vehicle_capacity)?;
    let n = customers.len();
    let num_cust = n - 1;
    if num_cust == 0 {
        return Ok(VrptwSummary {
            total_cost: 0.0,
            num_routes: 0,
            written_len: 0,
        });
    }
    if routes_out.len() < num_cust * 2 {
        return Err(RoutingError::DimensionMismatch {
            expected: num_cust * 2,
            actual: routes_out.len(),
        });
    }
    let mut cursor = scratch.cursor();
    let visited = cursor.alloc_slice::<u8>(n)?;
    let route = cursor.alloc_slice::<usize>(num_cust)?;
    let begin_times = cursor.alloc_slice::<f64>(num_cust)?;

    let mut written = 0usize;
    let mut num_routes = 0usize;
    let mut total_cost = 0.0;

    while let Some(seed) = select_seed_customer(customers, visited) {
        visited[seed] = 1;
        route[0] = seed;
        let mut rlen = 1usize;
        let mut load = customers[seed].demand;
        let mut rcost =
            recompute_schedule(customers, dist, &route[..rlen], &mut begin_times[..rlen]);

        loop {
            let mut best_u = 0usize;
            let mut best_pos = 0usize;
            let mut best_c2 = f64::NEG_INFINITY;
            let cap_tol = rel_tol(vehicle_capacity);
            for u in 1..n {
                if visited[u] != 0 || load + customers[u].demand - vehicle_capacity > cap_tol {
                    continue;
                }
                let mut best_c1 = f64::INFINITY;
                let mut u_pos = 0usize;
                for pos in 0..=rlen {
                    if let Some(c1) = evaluate_insertion(
                        customers,
                        dist,
                        &route[..rlen],
                        &begin_times[..rlen],
                        pos,
                        u,
                    ) && c1 < best_c1
                    {
                        best_c1 = c1;
                        u_pos = pos;
                    }
                }
                if best_c1.is_finite() {
                    let c2 = dist[u] - best_c1;
                    if c2 > best_c2 {
                        best_c2 = c2;
                        best_u = u;
                        best_pos = u_pos;
                    }
                }
            }
            if best_u == 0 {
                break;
            }
            for k in (best_pos..rlen).rev() {
                route[k + 1] = route[k];
            }
            route[best_pos] = best_u;
            rlen += 1;
            visited[best_u] = 1;
            load += customers[best_u].demand;
            rcost = recompute_schedule(customers, dist, &route[..rlen], &mut begin_times[..rlen]);
        }

        total_cost += rcost;
        for &node in &route[..rlen] {
            routes_out[written] = node;
            written += 1;
        }
        routes_out[written] = 0;
        written += 1;
        num_routes += 1;
    }

    Ok(VrptwSummary {
        total_cost,
        num_routes,
        written_len: written,
    })
}

/// Solves VRPTW via Solomon's I1 sequential insertion heuristic using preallocated `scratch`.
///
/// $$
/// \min \sum_k \operatorname{cost}(R_k) \quad \text{s.t.} \quad e_i \le b_i \le l_i,\ \sum_{i \in R_k} q_i \le Q
/// $$
///
/// Reference: Solomon (1987), DOI: `10.1287/opre.35.2.254`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Delegates insertion evaluation to [`solve_vrptw_solomon_in_place`] over `scratch`.
///
/// # Domain of Validity
/// Requires `customers.len() >= 1`, `dist.len() == n * n`, `vehicle_capacity > 0`, and feasible time windows.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn solve_vrptw_solomon(
    customers: &[VrptwCustomer],
    dist: &[f64],
    vehicle_capacity: f64,
    scratch: &mut OrScratch,
) -> Result<VrptwSolution, RoutingError> {
    let mut flat = vec![0usize; customers.len().saturating_mul(2).max(2)];
    let summary =
        solve_vrptw_solomon_in_place(customers, dist, vehicle_capacity, &mut flat, scratch)?;
    let mut routes = Vec::with_capacity(summary.num_routes);
    let mut current = Vec::new();
    for &node in &flat[..summary.written_len] {
        if node == 0 {
            if !current.is_empty() {
                routes.push(std::mem::take(&mut current));
            }
        } else {
            current.push(node);
        }
    }
    Ok(VrptwSolution {
        routes,
        total_cost: summary.total_cost,
    })
}
