// [cite:or]
//! Clarke-Wright parallel savings CVRP solver with 2-opt intra-route and relocate inter-route local search.

use super::{CvrpSolution, validate_distance_matrix};
use crate::error::RoutingError;
use crate::or::OrScratch;
use crate::or::numerics::rel_tol;
use math_commons::math_kernel::types::flatten_2d_index;

/// Zero-allocation summary returned by [`solve_cvrp_savings_in_place`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CvrpSummary {
    /// Total travel distance/cost across all vehicle routes.
    pub total_cost: f64,
    /// Number of active vehicle routes.
    pub num_routes: usize,
    /// Number of entries written into the flat `0`-delimited `routes_out` buffer.
    pub written_len: usize,
}

#[verified_engine::verified]
fn validate_cvrp_inputs(
    n: usize,
    dist: &[f64],
    demands: &[f64],
    capacity: f64,
) -> Result<(), RoutingError> {
    validate_distance_matrix(n, dist, 1, usize::MAX / 2)?;
    if demands.len() != n {
        return Err(RoutingError::DimensionMismatch {
            expected: n,
            actual: demands.len(),
        });
    }
    if !capacity.is_finite() || capacity <= 0.0 {
        return Err(RoutingError::InvalidParameter {
            name: "vehicle_capacity",
            value: capacity,
        });
    }
    for (idx, &dem) in demands.iter().enumerate() {
        if !dem.is_finite() || dem < 0.0 {
            return Err(RoutingError::InvalidParameter {
                name: "demands",
                value: dem,
            });
        }
        if idx > 0 && dem > capacity {
            return Err(RoutingError::Infeasible {
                reason: "customer demand exceeds vehicle capacity",
            });
        }
    }
    Ok(())
}

#[verified_engine::verified]
fn open_route_cost(n: usize, dist: &[f64], route: &[usize]) -> f64 {
    if route.is_empty() {
        return 0.0;
    }
    let mut cost = dist[route[0]];
    for k in 0..(route.len() - 1) {
        cost += dist[route[k] * n + route[k + 1]];
    }
    cost + dist[route[route.len() - 1] * n]
}

#[verified_engine::verified]
fn improve_open_route_2opt(n: usize, dist: &[f64], route: &mut [usize]) {
    let m = route.len();
    if m < 2 {
        return;
    }
    for _ in 0..16 {
        let mut improved = false;
        for i in 0..(m - 1) {
            for j in (i + 1)..m {
                let prev = if i == 0 { 0 } else { route[i - 1] };
                let next = if j + 1 == m { 0 } else { route[j + 1] };
                let mut old_c = dist[prev * n + route[i]] + dist[route[j] * n + next];
                let mut new_c = dist[prev * n + route[j]] + dist[route[i] * n + next];
                for k in i..j {
                    old_c += dist[route[k] * n + route[k + 1]];
                    new_c += dist[route[k + 1] * n + route[k]];
                }
                if old_c - new_c > rel_tol(old_c) {
                    route[i..=j].reverse();
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
}

struct CvrpState<'a> {
    route_of: &'a mut [usize],
    route_nodes: &'a mut [usize],
    route_len: &'a mut [usize],
    route_load: &'a mut [f64],
    stride: usize,
    capacity: f64,
}

#[verified_engine::verified]
fn oriented_chain_cost(
    n: usize,
    dist: &[f64],
    route: &[usize],
    reverse: bool,
) -> (usize, usize, f64) {
    let mut cost = 0.0;
    if reverse {
        for k in (1..route.len()).rev() {
            cost += dist[flatten_2d_index(route[k - 1], route[k], n)];
        }
        (route[route.len() - 1], route[0], cost)
    } else {
        for k in 0..(route.len() - 1) {
            cost += dist[flatten_2d_index(route[k + 1], route[k], n)];
        }
        (route[0], route[route.len() - 1], cost)
    }
}

#[verified_engine::verified]
fn try_merge_routes(n: usize, dist: &[f64], i: usize, j: usize, st: &mut CvrpState<'_>) {
    let ri = st.route_of[i];
    let rj = st.route_of[j];
    if ri == rj || st.route_load[ri] + st.route_load[rj] - st.capacity > rel_tol(st.capacity) {
        return;
    }
    let len_i = st.route_len[ri];
    let len_j = st.route_len[rj];
    let base_i = ri * st.stride;
    let base_j = rj * st.stride;
    let i_is_start = st.route_nodes[base_i] == i;
    let i_is_end = st.route_nodes[base_i + len_i - 1] == i;
    let j_is_start = st.route_nodes[base_j] == j;
    let j_is_end = st.route_nodes[base_j + len_j - 1] == j;
    if !(i_is_start || i_is_end) || !(j_is_start || j_is_end) {
        return;
    }
    let rev_i = i_is_start && !i_is_end;
    let rev_j = j_is_end && !j_is_start;
    let ri_slice = &st.route_nodes[base_i..base_i + len_i];
    let rj_slice = &st.route_nodes[base_j..base_j + len_j];
    let old_cost = open_route_cost(n, dist, ri_slice) + open_route_cost(n, dist, rj_slice);
    let (fi, li, ci) = oriented_chain_cost(n, dist, ri_slice, rev_i);
    let (fj, lj, cj) = oriented_chain_cost(n, dist, rj_slice, rev_j);
    let merged_cost = dist[fi] + ci + dist[flatten_2d_index(fj, li, n)] + cj + dist[lj * n];
    if !merged_cost.is_finite() || old_cost - merged_cost <= rel_tol(old_cost) {
        return;
    }
    if rev_i {
        st.route_nodes[base_i..base_i + len_i].reverse();
    }
    if rev_j {
        st.route_nodes[base_j..base_j + len_j].reverse();
    }
    for k in 0..len_j {
        let node = st.route_nodes[base_j + k];
        st.route_nodes[base_i + len_i + k] = node;
        st.route_of[node] = ri;
    }
    st.route_len[ri] = len_i + len_j;
    st.route_load[ri] += st.route_load[rj];
    st.route_len[rj] = 0;
    st.route_load[rj] = 0.0;
}

#[verified_engine::verified]
fn removal_delta(n: usize, dist: &[f64], route: &[usize], pos: usize) -> f64 {
    let u = route[pos];
    let prev = if pos == 0 { 0 } else { route[pos - 1] };
    let next = if pos + 1 == route.len() {
        0
    } else {
        route[pos + 1]
    };
    dist[flatten_2d_index(next, prev, n)]
        - dist[flatten_2d_index(u, prev, n)]
        - dist[flatten_2d_index(next, u, n)]
}

#[verified_engine::verified]
fn insertion_delta(n: usize, dist: &[f64], route: &[usize], pos: usize, u: usize) -> f64 {
    let prev = if pos == 0 { 0 } else { route[pos - 1] };
    let next = if pos == route.len() { 0 } else { route[pos] };
    dist[flatten_2d_index(u, prev, n)] + dist[flatten_2d_index(next, u, n)]
        - dist[flatten_2d_index(next, prev, n)]
}

#[verified_engine::verified]
fn relocate_pass(n: usize, dist: &[f64], demands: &[f64], st: &mut CvrpState<'_>) -> bool {
    let num_cust = st.stride;
    let mut improved = false;
    for r1 in 0..num_cust {
        let mut p1 = 0usize;
        while p1 < st.route_len[r1] {
            let b1 = r1 * num_cust;
            let u = st.route_nodes[b1 + p1];
            let r1_slice = &st.route_nodes[b1..b1 + st.route_len[r1]];
            let r1_cost = open_route_cost(n, dist, r1_slice);
            let rem_d = removal_delta(n, dist, r1_slice, p1);
            let mut best_gain = 0.0;
            let mut best_target = (r1, 0usize);
            let cap_tol = rel_tol(st.capacity);
            for r2 in 0..num_cust {
                if r2 == r1
                    || st.route_len[r2] == 0
                    || st.route_load[r2] + demands[u] - st.capacity > cap_tol
                {
                    continue;
                }
                let b2 = r2 * num_cust;
                let l2 = st.route_len[r2];
                let r2_slice = &st.route_nodes[b2..b2 + l2];
                let improve_tol = rel_tol(r1_cost + open_route_cost(n, dist, r2_slice));
                for p2 in 0..=l2 {
                    let delta = rem_d + insertion_delta(n, dist, r2_slice, p2, u);
                    if delta < -improve_tol && delta < best_gain {
                        best_gain = delta;
                        best_target = (r2, p2);
                    }
                }
            }
            if best_target.0 != r1 {
                let (r2, p2) = best_target;
                let l1 = st.route_len[r1];
                for k in p1..(l1 - 1) {
                    st.route_nodes[b1 + k] = st.route_nodes[b1 + k + 1];
                }
                st.route_len[r1] -= 1;
                st.route_load[r1] -= demands[u];
                let b2 = r2 * num_cust;
                let l2 = st.route_len[r2];
                for k in (p2..l2).rev() {
                    st.route_nodes[b2 + k + 1] = st.route_nodes[b2 + k];
                }
                st.route_nodes[b2 + p2] = u;
                st.route_len[r2] += 1;
                st.route_load[r2] += demands[u];
                improved = true;
            } else {
                p1 += 1;
            }
        }
    }
    improved
}

#[verified_engine::verified]
fn populate_savings_pairs(
    n: usize,
    dist: &[f64],
    savings_val: &mut [f64],
    savings_u: &mut [u32],
    savings_v: &mut [u32],
    order: &mut [usize],
) {
    let mut p = 0usize;
    for i in 1..n {
        for j in (i + 1)..n {
            let s1 = dist[i * n] + dist[j] - dist[flatten_2d_index(j, i, n)];
            let s2 = dist[j * n] + dist[i] - dist[flatten_2d_index(i, j, n)];
            savings_val[p] = if s1 >= s2 { s1 } else { s2 };
            savings_u[p] = if s1 >= s2 { i as u32 } else { j as u32 };
            savings_v[p] = if s1 >= s2 { j as u32 } else { i as u32 };
            order[p] = p;
            p += 1;
        }
    }
    order.sort_unstable_by(|&a, &b| savings_val[b].total_cmp(&savings_val[a]));
}

#[verified_engine::verified]
fn pack_cvrp_routes(
    n: usize,
    dist: &[f64],
    num_cust: usize,
    route_nodes: &[usize],
    route_len: &[usize],
    routes_out: &mut [usize],
) -> CvrpSummary {
    let mut written = 0usize;
    let mut num_routes = 0usize;
    let mut total_cost = 0.0;
    for (r, &len) in route_len.iter().enumerate().take(num_cust) {
        if len == 0 {
            continue;
        }
        let b = r * num_cust;
        total_cost += open_route_cost(n, dist, &route_nodes[b..b + len]);
        for k in 0..len {
            routes_out[written] = route_nodes[b + k];
            written += 1;
        }
        routes_out[written] = 0;
        written += 1;
        num_routes += 1;
    }
    CvrpSummary {
        total_cost,
        num_routes,
        written_len: written,
    }
}

/// Solves the Capacitated Vehicle Routing Problem via Clarke-Wright savings, 2-opt, and relocate in `scratch`.
///
/// $$
/// s(i, j) = d_{0i} + d_{0j} - d_{ij}, \qquad \sum_{i \in R_k} q_i \le Q
/// $$
///
/// Reference: Clarke & Wright (1964), DOI: `10.1287/opre.12.4.568`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Runs deterministic savings sorting, route merging, intra-route 2-opt, and inter-route relocate
/// inside `scratch` with zero heap allocations; `routes_out` receives `0`-separated customer sequences.
///
/// # Domain of Validity
/// Requires `n >= 1`, `dist.len() == n * n`, `demands.len() == n`, `vehicle_capacity > 0`,
/// `0 <= demands[i] <= vehicle_capacity` for all customers `i >= 1`, and `routes_out.len() >= 2 * n`.
#[verified_engine::verified]
pub fn solve_cvrp_savings_in_place(
    n: usize,
    dist: &[f64],
    demands: &[f64],
    vehicle_capacity: f64,
    routes_out: &mut [usize],
    scratch: &mut OrScratch,
) -> Result<CvrpSummary, RoutingError> {
    validate_cvrp_inputs(n, dist, demands, vehicle_capacity)?;
    let num_cust = n - 1;
    if num_cust == 0 {
        return Ok(CvrpSummary {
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
    let pair_count = num_cust * num_cust.saturating_sub(1) / 2;
    let mut cursor = scratch.cursor();
    let savings_val = cursor.alloc_slice::<f64>(pair_count)?;
    let savings_u = cursor.alloc_slice::<u32>(pair_count)?;
    let savings_v = cursor.alloc_slice::<u32>(pair_count)?;
    let order = cursor.alloc_slice::<usize>(pair_count)?;
    let mut st = CvrpState {
        route_nodes: cursor.alloc_slice::<usize>(num_cust * num_cust)?,
        route_len: cursor.alloc_slice::<usize>(num_cust)?,
        route_load: cursor.alloc_slice::<f64>(num_cust)?,
        route_of: cursor.alloc_slice::<usize>(n)?,
        stride: num_cust,
        capacity: vehicle_capacity,
    };

    for c in 0..num_cust {
        let cust = c + 1;
        st.route_nodes[c * num_cust] = cust;
        st.route_len[c] = 1;
        st.route_load[c] = demands[cust];
        st.route_of[cust] = c;
    }
    populate_savings_pairs(n, dist, savings_val, savings_u, savings_v, order);
    for &idx in order.iter() {
        if savings_val[idx] <= 0.0 {
            break;
        }
        try_merge_routes(
            n,
            dist,
            savings_u[idx] as usize,
            savings_v[idx] as usize,
            &mut st,
        );
    }
    for _ in 0..8 {
        for (r, &len) in st.route_len.iter().enumerate().take(num_cust) {
            if len >= 2 {
                let b = r * num_cust;
                improve_open_route_2opt(n, dist, &mut st.route_nodes[b..b + len]);
            }
        }
        if !relocate_pass(n, dist, demands, &mut st) {
            break;
        }
    }
    Ok(pack_cvrp_routes(
        n,
        dist,
        num_cust,
        st.route_nodes,
        st.route_len,
        routes_out,
    ))
}

/// Solves the Capacitated Vehicle Routing Problem via Clarke-Wright savings, 2-opt, and relocate.
///
/// $$
/// \min \sum_{k} \operatorname{cost}(R_k) \quad \text{s.t.} \quad \sum_{i \in R_k} q_i \le Q
/// $$
///
/// Reference: Clarke & Wright (1964), DOI: `10.1287/opre.12.4.568`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Delegates all savings, 2-opt, and relocate buffers to [`solve_cvrp_savings_in_place`] over `scratch`.
///
/// # Domain of Validity
/// Requires `n >= 1`, `dist.len() == n * n`, `demands.len() == n`, `vehicle_capacity > 0`,
/// and `0 <= demands[i] <= vehicle_capacity` for all customers `i >= 1`.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn solve_cvrp_savings(
    n: usize,
    dist: &[f64],
    demands: &[f64],
    vehicle_capacity: f64,
    scratch: &mut OrScratch,
) -> Result<CvrpSolution, RoutingError> {
    let mut flat = vec![0usize; n.saturating_mul(2).max(2)];
    let summary =
        solve_cvrp_savings_in_place(n, dist, demands, vehicle_capacity, &mut flat, scratch)?;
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
    Ok(CvrpSolution {
        routes,
        total_cost: summary.total_cost,
    })
}
