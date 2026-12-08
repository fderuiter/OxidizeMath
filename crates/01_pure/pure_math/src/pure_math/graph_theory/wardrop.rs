//! Zero-allocation Frank-Wolfe Wardrop congestion routing solver on directed affine-latency graphs.
//!
//! Models flow-dependent affine edge latencies $l_e(f_e) = a_e f_e + b_e$ ($a_e, b_e \ge 0$)
//! and computes Wardrop Nash equilibrium flows by minimizing Beckmann's convex potential
//! $\Phi(f) = \sum_e (\frac{1}{2} a_e f_e^2 + b_e f_e)$ via Frank-Wolfe over preallocated buffers.

use math_memory::{ArenaRegion, FlagRegion, OwnedByteArena};
use thiserror::Error;

const INITIAL_NODE_CAP: usize = 64;
const INITIAL_EDGE_CAP: usize = 128;
const MAX_FW_ITERS: usize = 200;

/// Non-negative affine congestion latency function $l_e(f_e) = a_e f_e + b_e$.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct AffineLatency {
    /// Congestion slope $a_e \ge 0$.
    pub a: f64,
    /// Free-flow base latency $b_e \ge 0$.
    pub b: f64,
}

impl AffineLatency {
    /// Clamps `a` and `b` to finite non-negative numbers.
    #[must_use]
    #[verified_engine::verified]
    pub fn clamped(a: f64, b: f64) -> Self {
        let out = Self {
            a: if a.is_finite() { a.max(0.0) } else { 0.0 },
            b: if b.is_finite() { b.max(0.0) } else { 0.0 },
        };
        debug_assert!(out.a >= 0.0 && out.b >= 0.0);
        out
    }

    /// Evaluates $l_e(f_e) = a_e f_e + b_e$ for non-negative flow.
    #[must_use]
    #[verified_engine::verified]
    pub fn eval(self, flow: f64) -> f64 {
        let latency = self.a.max(0.0) * flow.max(0.0) + self.b.max(0.0);
        debug_assert!(!latency.is_nan());
        latency
    }

    /// Checks finiteness and non-negativity of both affine coefficients.
    #[must_use]
    #[verified_engine::verified]
    pub fn is_valid(self) -> bool {
        self.a.is_finite() && self.b.is_finite() && self.a >= 0.0 && self.b >= 0.0
    }
}

/// Failure modes when solving for Wardrop equilibrium on a directed network.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum WardropError {
    /// Source or sink node does not exist in the graph.
    #[error("source or sink node does not exist in the graph")]
    MissingTerminal,
    /// No directed path connects `s` to `t`.
    #[error("no directed path connects source to sink")]
    Unreachable,
    /// Commuter demand is negative, `NaN`, or infinite.
    #[error("commuter demand must be finite and non-negative")]
    InvalidDemand,
    /// Output flow or latency slice is shorter than the prepared edge count.
    #[error("output flow or latency slice is shorter than the prepared edge count")]
    OutputSliceTooSmall,
}

/// Summary metrics from a converged Frank-Wolfe Wardrop equilibrium run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WardropSummary {
    /// Average commuter travel latency across active routes.
    pub commuter_latency: f64,
    /// Minimized Beckmann convex potential $\Phi(f)$.
    pub beckmann_potential: f64,
    /// Terminal Frank-Wolfe duality gap.
    pub duality_gap: f64,
    /// Iterations executed.
    pub iterations: usize,
}

/// Preallocated scratch workspace for zero-allocation Frank-Wolfe routing.
#[derive(Clone, Debug)]
pub struct FrankWolfeScratch {
    num_nodes: usize,
    num_edges: usize,
    arena: OwnedByteArena,
    dense_nodes: ArenaRegion<usize>,
    edge_u: ArenaRegion<usize>,
    edge_v: ArenaRegion<usize>,
    edge_active: FlagRegion,
    clamped_a: ArenaRegion<f64>,
    clamped_b: ArenaRegion<f64>,
    dist: ArenaRegion<f64>,
    visited: FlagRegion,
    prev_edge: ArenaRegion<usize>,
    aux_flow: ArenaRegion<f64>,
    /// Reusable counterfactual edge-flow buffer sized to the prepared topology.
    pub baseline_flows: Vec<f64>,
    /// Reusable counterfactual edge-latency buffer sized to the prepared topology.
    pub baseline_latencies: Vec<f64>,
    /// Reusable demand-sweep edge-flow buffer sized to the prepared topology.
    pub sweep_flows: Vec<f64>,
    /// Reusable demand-sweep edge-latency buffer sized to the prepared topology.
    pub sweep_latencies: Vec<f64>,
}

impl Default for FrankWolfeScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl FrankWolfeScratch {
    /// Allocates reusable scratch workspace with default node and edge capacities.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "constructor")]
    pub fn new() -> Self {
        let initial = FrankWolfeRegions::plan(INITIAL_NODE_CAP, INITIAL_EDGE_CAP);
        Self {
            num_nodes: 0,
            num_edges: 0,
            arena: OwnedByteArena::with_capacity(initial.layout.total_bytes()),
            dense_nodes: ArenaRegion::empty(),
            edge_u: ArenaRegion::empty(),
            edge_v: ArenaRegion::empty(),
            edge_active: FlagRegion::empty(),
            clamped_a: ArenaRegion::empty(),
            clamped_b: ArenaRegion::empty(),
            dist: ArenaRegion::empty(),
            visited: FlagRegion::empty(),
            prev_edge: ArenaRegion::empty(),
            aux_flow: ArenaRegion::empty(),
            baseline_flows: Vec::with_capacity(INITIAL_EDGE_CAP),
            baseline_latencies: Vec::with_capacity(INITIAL_EDGE_CAP),
            sweep_flows: Vec::with_capacity(INITIAL_EDGE_CAP),
            sweep_latencies: Vec::with_capacity(INITIAL_EDGE_CAP),
        }
    }

    /// Indexes `node_ids` and directed `edges` (`(u, v, default_b)`) with clamped `latencies`.
    #[verified_engine::verified(alloc_ok = "workspace_prepare")]
    pub fn prepare_topology<I: IntoIterator<Item = usize>>(
        &mut self,
        node_ids: I,
        edges: &[(usize, usize, f64)],
        latencies: &[AffineLatency],
    ) {
        let mut nodes: Vec<usize> = node_ids.into_iter().collect();
        nodes.sort_unstable();
        nodes.dedup();
        let n = nodes.len();
        let m = edges.len();
        let regions = FrankWolfeRegions::plan(n, m);
        self.num_nodes = n;
        self.num_edges = m;
        self.arena.ensure_layout(&regions.layout);
        self.dense_nodes = regions.dense_nodes;
        self.edge_u = regions.edge_u;
        self.edge_v = regions.edge_v;
        self.edge_active = regions.edge_active;
        self.clamped_a = regions.clamped_a;
        self.clamped_b = regions.clamped_b;
        self.dist = regions.dist;
        self.visited = regions.visited;
        self.prev_edge = regions.prev_edge;
        self.aux_flow = regions.aux_flow;

        self.baseline_flows.resize(m, 0.0);
        self.baseline_latencies.resize(m, 0.0);
        self.sweep_flows.resize(m, 0.0);
        self.sweep_latencies.resize(m, 0.0);

        let mut cur = self.arena.raw_cursor();
        let dense_nodes = cur.region_mut(self.dense_nodes);
        dense_nodes.copy_from_slice(&nodes);
        let edge_u = cur.region_mut(self.edge_u);
        let edge_v = cur.region_mut(self.edge_v);
        let mut edge_active = cur.flags_mut(self.edge_active);
        let clamped_a = cur.region_mut(self.clamped_a);
        let clamped_b = cur.region_mut(self.clamped_b);
        cur.region_mut(self.dist).fill(f64::INFINITY);
        cur.flags_mut(self.visited).clear();
        cur.region_mut(self.prev_edge).fill(usize::MAX);
        cur.region_mut(self.aux_flow).fill(0.0);

        for (i, &(u, v, w)) in edges.iter().enumerate() {
            let lat = latencies
                .get(i)
                .copied()
                .unwrap_or_else(|| AffineLatency::clamped(0.0, w));
            let c = AffineLatency::clamped(lat.a, lat.b);
            let u_d = dense_nodes.binary_search(&u).ok();
            let v_d = dense_nodes.binary_search(&v).ok();
            edge_u[i] = u_d.unwrap_or(0);
            edge_v[i] = v_d.unwrap_or(0);
            edge_active.set(i, u_d.is_some() && v_d.is_some());
            clamped_a[i] = c.a;
            clamped_b[i] = c.b;
        }
        debug_assert_eq!(self.num_edges, m);
    }

    #[verified_engine::verified]
    fn shortest_path_in_place(
        &mut self,
        s_idx: usize,
        t_idx: usize,
        flows: &[f64],
        skip_edge: Option<usize>,
    ) -> bool {
        let n = self.num_nodes;
        let m = self.num_edges;
        let mut cur = self.arena.raw_cursor();
        let _ = cur.region_mut(self.dense_nodes);
        let edge_u = cur.region_mut(self.edge_u);
        let edge_v = cur.region_mut(self.edge_v);
        let edge_active = cur.flags_mut(self.edge_active);
        let clamped_a = cur.region_mut(self.clamped_a);
        let clamped_b = cur.region_mut(self.clamped_b);
        let dist = cur.region_mut(self.dist);
        let mut visited = cur.flags_mut(self.visited);
        let prev_edge = cur.region_mut(self.prev_edge);

        dist.fill(f64::INFINITY);
        visited.clear();
        prev_edge.fill(usize::MAX);
        dist[s_idx] = 0.0;

        for _ in 0..n {
            let mut best_u = None;
            let mut best_d = f64::INFINITY;
            for (u, d) in dist.iter().copied().enumerate().take(n) {
                if !visited.get(u) && d < best_d {
                    best_d = d;
                    best_u = Some(u);
                }
            }
            let Some(u) = best_u else {
                break;
            };
            if u == t_idx {
                break;
            }
            visited.set(u, true);

            for (e, flow) in flows.iter().copied().enumerate().take(m) {
                if !edge_active.get(e) || skip_edge == Some(e) || edge_u[e] != u {
                    continue;
                }
                let v = edge_v[e];
                let cand = best_d + clamped_a[e] * flow + clamped_b[e];
                if cand < dist[v] {
                    dist[v] = cand;
                    prev_edge[v] = e;
                }
            }
        }
        dist[t_idx].is_finite()
    }

    #[verified_engine::verified]
    fn route_demand_along_tree(&mut self, s_idx: usize, t_idx: usize, demand: f64) -> bool {
        let n = self.num_nodes;
        let mut cur_raw = self.arena.raw_cursor();
        let _ = cur_raw.region_mut(self.dense_nodes);
        let edge_u = cur_raw.region_mut(self.edge_u);
        let _ = cur_raw.region_mut(self.edge_v);
        let _ = cur_raw.flags_mut(self.edge_active);
        let _ = cur_raw.region_mut(self.clamped_a);
        let _ = cur_raw.region_mut(self.clamped_b);
        let _ = cur_raw.region_mut(self.dist);
        let _ = cur_raw.flags_mut(self.visited);
        let prev_edge = cur_raw.region_mut(self.prev_edge);
        let aux_flow = cur_raw.region_mut(self.aux_flow);

        aux_flow.fill(0.0);
        if s_idx == t_idx {
            return true;
        }
        let mut cur = t_idx;
        for _ in 0..n {
            if cur == s_idx {
                return true;
            }
            let e = prev_edge[cur];
            if e == usize::MAX {
                return false;
            }
            aux_flow[e] += demand;
            cur = edge_u[e];
        }
        cur == s_idx
    }
}

/// Solves Wardrop equilibrium in place using Frank-Wolfe with zero heap allocations.
///
/// Minimizes Beckmann's strictly convex congestion potential over directed $s$-$t$ path flows
/// $$\min_{f \in \mathcal{F}(d)} \Phi(f) = \sum_{e \in E} \int_0^{f_e} (a_e u + b_e)\,du = \sum_{e \in E} \Bigl(\tfrac{1}{2} a_e f_e^2 + b_e f_e\Bigr)$$
/// via Frank-Wolfe conditional-gradient steps with exact quadratic line search per Frank & Wolfe
/// (1956), *Naval Research Logistics Quarterly* 3(1-2), 95-110 (`DOI: 10.1002/nav.3800030109`)
/// and Braess, Nagurney & Wakolbinger (2005), *Transportation Science* 39(4), 446-450
/// (`DOI: 10.1287/trsc.1050.0127`).
///
/// # Stability
/// Clamps affine slopes and offsets to $a_e, b_e \ge 0$, ensuring convex quadratic subproblems,
/// bounded step sizes $\gamma \in [0, 1]$, and monotone decrease of $\Phi(f)$ until duality gap
/// $\le 10^{-10}$ or `200` iterations.
///
/// # Domain of Validity
/// Requires `scratch` prepared via [`FrankWolfeScratch::prepare_topology`], `out_flows` and
/// `out_latencies` slices of length at least `|E|`, and non-negative finite demand $d \ge 0$ on a
/// graph containing a directed $s \to t$ path after excluding `skip_edge`.
///
/// # Examples
///
/// ```
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::pure_math::graph_theory::wardrop::{
///     AffineLatency, FrankWolfeScratch, solve_wardrop_in_place,
/// };
///
/// let edges = [(0, 1, 0.0), (1, 3, 1.0), (0, 2, 1.0), (2, 3, 0.0), (1, 2, 0.0)];
/// let latencies = [
///     AffineLatency::clamped(1.0, 0.0),
///     AffineLatency::clamped(0.0, 1.0),
///     AffineLatency::clamped(0.0, 1.0),
///     AffineLatency::clamped(1.0, 0.0),
///     AffineLatency::clamped(0.0, 0.0),
/// ];
/// let mut scratch = FrankWolfeScratch::new();
/// scratch.prepare_topology(0..4, &edges, &latencies);
/// let mut flows = [0.0; 5];
/// let mut lats = [0.0; 5];
/// let closed = solve_wardrop_in_place(&mut scratch, 0, 3, 1.0, Some(4), &mut flows, &mut lats)
///     .unwrap();
/// let opened = solve_wardrop_in_place(&mut scratch, 0, 3, 1.0, None, &mut flows, &mut lats)
///     .unwrap();
/// assert!((closed.commuter_latency - 1.50).abs() < 1e-6);
/// assert!((opened.commuter_latency - 2.00).abs() < 1e-6);
/// ```
#[verified_engine::verified]
pub fn solve_wardrop_in_place(
    scratch: &mut FrankWolfeScratch,
    source_id: usize,
    sink_id: usize,
    demand: f64,
    skip_edge: Option<usize>,
    out_flows: &mut [f64],
    out_latencies: &mut [f64],
) -> Result<WardropSummary, WardropError> {
    let m = scratch.num_edges;
    if out_flows.len() < m || out_latencies.len() < m {
        return Err(WardropError::OutputSliceTooSmall);
    }
    if !demand.is_finite() || demand < 0.0 {
        return Err(WardropError::InvalidDemand);
    }
    let dense_nodes = scratch.arena.region_slice(scratch.dense_nodes);
    let Ok(s_idx) = dense_nodes.binary_search(&source_id) else {
        return Err(WardropError::MissingTerminal);
    };
    let Ok(t_idx) = dense_nodes.binary_search(&sink_id) else {
        return Err(WardropError::MissingTerminal);
    };
    out_flows[..m].fill(0.0);

    if !scratch.shortest_path_in_place(s_idx, t_idx, &out_flows[..m], skip_edge)
        || !scratch.route_demand_along_tree(s_idx, t_idx, demand)
    {
        return Err(WardropError::Unreachable);
    }
    out_flows[..m].copy_from_slice(&scratch.arena.region_slice(scratch.aux_flow)[..m]);

    let mut gap = 0.0;
    let mut iters = 0;
    for iter in 0..MAX_FW_ITERS {
        iters = iter + 1;
        if !scratch.shortest_path_in_place(s_idx, t_idx, &out_flows[..m], skip_edge)
            || !scratch.route_demand_along_tree(s_idx, t_idx, demand)
        {
            return Err(WardropError::Unreachable);
        }
        let total_cost;
        (gap, total_cost) = compute_fw_gap_and_cost(scratch, &out_flows[..m], skip_edge);
        if gap <= 1e-10 * total_cost {
            break;
        }
        let gamma = exact_line_search_step(scratch, &out_flows[..m], gap, skip_edge);
        let aux_flow = scratch.arena.region_slice(scratch.aux_flow);
        for (f, &y) in out_flows[..m].iter_mut().zip(aux_flow.iter()) {
            *f = (*f + gamma * (y - *f)).max(0.0);
        }
    }

    Ok(summarize_equilibrium(
        scratch,
        t_idx,
        (demand, gap, iters),
        skip_edge,
        &out_flows[..m],
        &mut out_latencies[..m],
    ))
}

#[path = "wardrop_helpers.rs"]
mod wardrop_helpers;
use wardrop_helpers::{
    FrankWolfeRegions, compute_fw_gap_and_cost, exact_line_search_step, summarize_equilibrium,
};

#[cfg(test)]
#[path = "wardrop_tests.rs"]
mod tests;

// [cite:dijkstra]
