//! Arena layout planning and Frank-Wolfe objective/line-search helpers for Wardrop routing.

use super::{FrankWolfeScratch, WardropSummary};
use math_memory::{ArenaLayout, ArenaRegion, FlagRegion};

pub(super) struct FrankWolfeRegions {
    pub(super) layout: ArenaLayout,
    pub(super) dense_nodes: ArenaRegion<usize>,
    pub(super) edge_u: ArenaRegion<usize>,
    pub(super) edge_v: ArenaRegion<usize>,
    pub(super) edge_active: FlagRegion,
    pub(super) clamped_a: ArenaRegion<f64>,
    pub(super) clamped_b: ArenaRegion<f64>,
    pub(super) dist: ArenaRegion<f64>,
    pub(super) visited: FlagRegion,
    pub(super) prev_edge: ArenaRegion<usize>,
    pub(super) aux_flow: ArenaRegion<f64>,
}

impl FrankWolfeRegions {
    pub(super) fn plan(n: usize, m: usize) -> Self {
        let mut layout = ArenaLayout::new();
        let dense_nodes = layout.reserve::<usize>(n).expect("dense_nodes layout");
        let edge_u = layout.reserve::<usize>(m).expect("edge_u layout");
        let edge_v = layout.reserve::<usize>(m).expect("edge_v layout");
        let edge_active = layout.reserve_flags(m).expect("edge_active layout");
        let clamped_a = layout.reserve::<f64>(m).expect("clamped_a layout");
        let clamped_b = layout.reserve::<f64>(m).expect("clamped_b layout");
        let dist = layout.reserve::<f64>(n).expect("dist layout");
        let visited = layout.reserve_flags(n).expect("visited layout");
        let prev_edge = layout.reserve::<usize>(n).expect("prev_edge layout");
        let aux_flow = layout.reserve::<f64>(m).expect("aux_flow layout");
        Self {
            layout,
            dense_nodes,
            edge_u,
            edge_v,
            edge_active,
            clamped_a,
            clamped_b,
            dist,
            visited,
            prev_edge,
            aux_flow,
        }
    }
}

#[verified_engine::verified]
pub(super) fn compute_fw_gap_and_cost(
    scratch: &FrankWolfeScratch,
    flows: &[f64],
    skip_edge: Option<usize>,
) -> (f64, f64) {
    let clamped_a = scratch.arena.region_slice(scratch.clamped_a);
    let clamped_b = scratch.arena.region_slice(scratch.clamped_b);
    let aux_flow = scratch.arena.region_slice(scratch.aux_flow);
    let mut gap = 0.0;
    let mut total_cost = 0.0;
    for (e, flow) in flows.iter().copied().enumerate() {
        if !scratch.arena.flag_get(scratch.edge_active, e) || skip_edge == Some(e) {
            continue;
        }
        let lat = clamped_a[e] * flow + clamped_b[e];
        total_cost += flow * lat;
        gap += (flow - aux_flow[e]) * lat;
    }
    (gap.max(0.0), total_cost.max(0.0))
}

#[verified_engine::verified]
pub(super) fn exact_line_search_step(
    scratch: &FrankWolfeScratch,
    flows: &[f64],
    gap: f64,
    skip_edge: Option<usize>,
) -> f64 {
    let clamped_a = scratch.arena.region_slice(scratch.clamped_a);
    let aux_flow = scratch.arena.region_slice(scratch.aux_flow);
    let mut curvature = 0.0;
    for (e, flow) in flows.iter().copied().enumerate() {
        if !scratch.arena.flag_get(scratch.edge_active, e) || skip_edge == Some(e) {
            continue;
        }
        let diff = aux_flow[e] - flow;
        curvature += clamped_a[e] * diff * diff;
    }
    let ratio = if curvature > 0.0 {
        gap / curvature
    } else {
        f64::NAN
    };
    if ratio.is_finite() {
        ratio.clamp(0.0, 1.0)
    } else if gap > 0.0 {
        1.0
    } else {
        0.0
    }
}

#[verified_engine::verified]
pub(super) fn summarize_equilibrium(
    scratch: &FrankWolfeScratch,
    t_idx: usize,
    (demand, gap, iterations): (f64, f64, usize),
    skip_edge: Option<usize>,
    flows: &[f64],
    out_latencies: &mut [f64],
) -> WardropSummary {
    let clamped_a = scratch.arena.region_slice(scratch.clamped_a);
    let clamped_b = scratch.arena.region_slice(scratch.clamped_b);
    let dist = scratch.arena.region_slice(scratch.dist);
    let mut total_cost = 0.0;
    let mut potential = 0.0;
    for e in 0..flows.len() {
        if !scratch.arena.flag_get(scratch.edge_active, e) || skip_edge == Some(e) {
            out_latencies[e] = 0.0;
            continue;
        }
        let f = flows[e];
        let a = clamped_a[e];
        let b = clamped_b[e];
        let lat = a * f + b;
        out_latencies[e] = lat;
        total_cost += f * lat;
        potential += 0.5 * a * f * f + b * f;
    }
    let commuter_latency = if demand > 1e-30 {
        total_cost / demand
    } else {
        dist.get(t_idx).copied().unwrap_or(0.0)
    };
    debug_assert!(commuter_latency.is_finite());
    WardropSummary {
        commuter_latency,
        beckmann_potential: potential,
        duality_gap: gap,
        iterations,
    }
}
