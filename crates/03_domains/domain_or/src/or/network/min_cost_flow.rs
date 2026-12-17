// [cite:or]
//! Successive shortest paths minimum-cost flow solver over CSR residual networks in `OrScratch`.

use super::MinCostFlowSolution;
use crate::error::NetworkFlowError;
use crate::or::OrScratch;
use crate::or::numerics::rel_tol;

/// Directed capacitated arc with per-unit routing cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MinCostFlowArc {
    /// Tail vertex index `u < num_nodes`.
    pub from: usize,
    /// Head vertex index `v < num_nodes`.
    pub to: usize,
    /// Nonnegative flow capacity.
    pub capacity: f64,
    /// Finite per-unit flow cost.
    pub unit_cost: f64,
}

/// Zero-allocation summary returned by [`solve_min_cost_flow_in_place`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MinCostFlowSummary {
    /// Total flow routed from `source` to `sink`.
    pub total_flow: f64,
    /// Minimum total cost achieved for `total_flow`.
    pub total_cost: f64,
    /// Number of shortest augmenting path iterations executed.
    pub augmenting_steps: usize,
}

#[verified_engine::verified]
fn validate_mcf_inputs(
    num_nodes: usize,
    arcs: &[MinCostFlowArc],
    source: usize,
    sink: usize,
    target_flow: f64,
    flows_out: &[f64],
) -> Result<(), NetworkFlowError> {
    if num_nodes < 2 {
        return Err(NetworkFlowError::InvalidParameter {
            name: "num_nodes",
            value: num_nodes as f64,
        });
    }
    if source >= num_nodes {
        return Err(NetworkFlowError::InvalidVertex {
            vertex: source,
            num_nodes,
        });
    }
    if sink >= num_nodes {
        return Err(NetworkFlowError::InvalidVertex {
            vertex: sink,
            num_nodes,
        });
    }
    if source == sink {
        return Err(NetworkFlowError::Infeasible {
            reason: "source and sink must be distinct vertices",
        });
    }
    if target_flow.is_nan() || target_flow < 0.0 {
        return Err(NetworkFlowError::InvalidParameter {
            name: "target_flow",
            value: target_flow,
        });
    }
    if flows_out.len() != arcs.len() {
        return Err(NetworkFlowError::DimensionMismatch {
            expected: arcs.len(),
            actual: flows_out.len(),
        });
    }
    for arc in arcs {
        if arc.from >= num_nodes {
            return Err(NetworkFlowError::InvalidVertex {
                vertex: arc.from,
                num_nodes,
            });
        }
        if arc.to >= num_nodes {
            return Err(NetworkFlowError::InvalidVertex {
                vertex: arc.to,
                num_nodes,
            });
        }
        if !arc.capacity.is_finite() || arc.capacity < 0.0 {
            return Err(NetworkFlowError::InvalidParameter {
                name: "capacity",
                value: arc.capacity,
            });
        }
        if !arc.unit_cost.is_finite() {
            return Err(NetworkFlowError::InvalidParameter {
                name: "unit_cost",
                value: arc.unit_cost,
            });
        }
    }
    Ok(())
}

struct CsrResidual<'a> {
    head_offsets: &'a mut [usize],
    csr_arcs: &'a mut [usize],
    arc_to: &'a mut [usize],
    arc_cap: &'a mut [f64],
    arc_cost: &'a mut [f64],
}

struct SpfaScratch<'a> {
    dist: &'a mut [f64],
    parent_node: &'a mut [usize],
    parent_arc: &'a mut [usize],
    in_queue: &'a mut [u8],
    relax_count: &'a mut [usize],
    queue: &'a mut [usize],
}

#[verified_engine::verified]
fn build_csr_residual(
    num_nodes: usize,
    arcs: &[MinCostFlowArc],
    write_cursor: &mut [usize],
    csr: &mut CsrResidual<'_>,
) {
    csr.head_offsets.fill(0);
    for arc in arcs {
        csr.head_offsets[arc.from + 1] += 1;
        csr.head_offsets[arc.to + 1] += 1;
    }
    math_scalars::csr_prefix_sum_and_cursors(csr.head_offsets, &mut write_cursor[..num_nodes]);
    for (e, arc) in arcs.iter().enumerate() {
        let fwd = 2 * e;
        let rev = 2 * e + 1;
        csr.arc_to[fwd] = arc.to;
        csr.arc_cap[fwd] = arc.capacity;
        csr.arc_cost[fwd] = arc.unit_cost;
        csr.arc_to[rev] = arc.from;
        csr.arc_cap[rev] = 0.0;
        csr.arc_cost[rev] = -arc.unit_cost;

        let pu = write_cursor[arc.from];
        csr.csr_arcs[pu] = fwd;
        write_cursor[arc.from] = pu + 1;

        let pv = write_cursor[arc.to];
        csr.csr_arcs[pv] = rev;
        write_cursor[arc.to] = pv + 1;
    }
}

#[derive(Clone, Copy)]
struct McfTolerances {
    cap_eps: f64,
    cost_eps: f64,
}

#[verified_engine::verified]
fn compute_mcf_tolerances(
    num_nodes: usize,
    arcs: &[MinCostFlowArc],
    target_flow: f64,
) -> McfTolerances {
    let mut cap_scale = if target_flow.is_finite() {
        target_flow
    } else {
        0.0
    };
    let mut max_unit_cost = 0.0f64;
    for arc in arcs {
        cap_scale = cap_scale.max(arc.capacity);
        max_unit_cost = max_unit_cost.max(arc.unit_cost.abs());
    }
    let nodes = num_nodes as f64;
    let cost_scale = max_unit_cost * nodes;
    let cost_eps = if cost_scale.is_finite() {
        rel_tol(cost_scale)
    } else {
        rel_tol(max_unit_cost) * nodes
    };
    McfTolerances {
        cap_eps: rel_tol(cap_scale),
        cost_eps,
    }
}

#[verified_engine::verified]
fn spfa_shortest_path(
    num_nodes: usize,
    source: usize,
    sink: usize,
    tol: McfTolerances,
    csr: &CsrResidual<'_>,
    spfa: &mut SpfaScratch<'_>,
) -> Result<bool, NetworkFlowError> {
    spfa.dist.fill(f64::INFINITY);
    spfa.parent_node.fill(usize::MAX);
    spfa.parent_arc.fill(usize::MAX);
    spfa.in_queue.fill(0);
    spfa.relax_count.fill(0);
    spfa.dist[source] = 0.0;
    let mut head = 0usize;
    let mut tail = 0usize;
    spfa.queue[tail] = source;
    tail = (tail + 1) % num_nodes;
    spfa.in_queue[source] = 1;
    let mut count = 1usize;

    while count > 0 {
        let u = spfa.queue[head];
        head = (head + 1) % num_nodes;
        count -= 1;
        spfa.in_queue[u] = 0;
        let du = spfa.dist[u];
        for &a in &csr.csr_arcs[csr.head_offsets[u]..csr.head_offsets[u + 1]] {
            if csr.arc_cap[a] <= tol.cap_eps {
                continue;
            }
            let v = csr.arc_to[a];
            let cand = du + csr.arc_cost[a];
            if spfa.dist[v] - cand > tol.cost_eps {
                spfa.dist[v] = cand;
                spfa.parent_node[v] = u;
                spfa.parent_arc[v] = a;
                if spfa.in_queue[v] == 0 {
                    spfa.relax_count[v] += 1;
                    if spfa.relax_count[v] > num_nodes {
                        return Err(NetworkFlowError::Infeasible {
                            reason: "negative-cost residual cycle detected",
                        });
                    }
                    spfa.queue[tail] = v;
                    tail = (tail + 1) % num_nodes;
                    count += 1;
                    spfa.in_queue[v] = 1;
                }
            }
        }
    }
    Ok(spfa.dist[sink].is_finite())
}

/// Solves minimum-cost flow via successive shortest paths over a CSR residual network in `scratch`.
///
/// $$
/// \min_{f} \sum_{(u,v) \in E} c_{uv} f_{uv}
/// \quad \text{s.t.} \quad 0 \le f_{uv} \le u_{uv},\ \sum_{v} f_{sv} - \sum_{v} f_{vs} = F
/// $$
///
/// Reference: Ahuja, Magnanti & Orlin (1993), *Network Flows*, Ch. 9; DOI: `10.1287/opre.41.4.623`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Builds a flat CSR residual graph inside `scratch` and routes flow along minimum-cost
/// augmenting paths with negative-cycle detection and zero heap allocations.
///
/// # Domain of Validity
/// Requires `num_nodes >= 2`, distinct `source`/`sink < num_nodes`, nonnegative `target_flow`
/// (pass `f64::INFINITY` for maximum flow at minimum cost), finite arc costs, nonnegative capacities,
/// and `flows_out.len() == arcs.len()`.
#[verified_engine::verified]
pub fn solve_min_cost_flow_in_place(
    num_nodes: usize,
    arcs: &[MinCostFlowArc],
    source: usize,
    sink: usize,
    target_flow: f64,
    flows_out: &mut [f64],
    scratch: &mut OrScratch,
) -> Result<MinCostFlowSummary, NetworkFlowError> {
    validate_mcf_inputs(num_nodes, arcs, source, sink, target_flow, flows_out)?;
    flows_out.fill(0.0);
    if target_flow == 0.0 || arcs.is_empty() {
        return Ok(MinCostFlowSummary {
            total_flow: 0.0,
            total_cost: 0.0,
            augmenting_steps: 0,
        });
    }
    let m2 = arcs.len() * 2;
    let mut cursor = scratch.cursor();
    let write_cursor = cursor.alloc_slice::<usize>(num_nodes)?;
    let mut csr = CsrResidual {
        head_offsets: cursor.alloc_slice::<usize>(num_nodes + 1)?,
        csr_arcs: cursor.alloc_slice::<usize>(m2)?,
        arc_to: cursor.alloc_slice::<usize>(m2)?,
        arc_cap: cursor.alloc_slice::<f64>(m2)?,
        arc_cost: cursor.alloc_slice::<f64>(m2)?,
    };
    let mut spfa = SpfaScratch {
        dist: cursor.alloc_slice::<f64>(num_nodes)?,
        parent_node: cursor.alloc_slice::<usize>(num_nodes)?,
        parent_arc: cursor.alloc_slice::<usize>(num_nodes)?,
        in_queue: cursor.alloc_slice::<u8>(num_nodes)?,
        relax_count: cursor.alloc_slice::<usize>(num_nodes)?,
        queue: cursor.alloc_slice::<usize>(num_nodes)?,
    };

    build_csr_residual(num_nodes, arcs, write_cursor, &mut csr);
    let tol = compute_mcf_tolerances(num_nodes, arcs, target_flow);

    let mut total_flow = 0.0;
    let mut total_cost = 0.0;
    let mut steps = 0usize;
    while target_flow - total_flow > tol.cap_eps {
        let found = spfa_shortest_path(num_nodes, source, sink, tol, &csr, &mut spfa)?;
        if !found {
            break;
        }
        let mut push = target_flow - total_flow;
        let mut v = sink;
        while v != source {
            let a = spfa.parent_arc[v];
            if csr.arc_cap[a] < push {
                push = csr.arc_cap[a];
            }
            v = spfa.parent_node[v];
        }
        let mut v = sink;
        while v != source {
            let a = spfa.parent_arc[v];
            csr.arc_cap[a] -= push;
            csr.arc_cap[a ^ 1] += push;
            v = spfa.parent_node[v];
        }
        total_flow += push;
        total_cost += push * spfa.dist[sink];
        steps += 1;
    }
    for (e, arc) in arcs.iter().enumerate() {
        flows_out[e] = arc.capacity - csr.arc_cap[2 * e];
    }
    Ok(MinCostFlowSummary {
        total_flow,
        total_cost,
        augmenting_steps: steps,
    })
}

/// Solves minimum-cost flow via successive shortest paths over a CSR residual network using `scratch`.
///
/// $$
/// \min_{f} \sum_{(u,v) \in E} c_{uv} f_{uv} \quad \text{s.t.} \quad 0 \le f_{uv} \le u_{uv}
/// $$
///
/// Reference: Ahuja, Magnanti & Orlin (1993), DOI: `10.1287/opre.41.4.623`; see [`docs/math_specs/domain_or.md`](../../../../../../docs/math_specs/domain_or.md).
///
/// # Stability
/// Delegates CSR residual construction and augmenting-path search to [`solve_min_cost_flow_in_place`].
///
/// # Domain of Validity
/// Requires `num_nodes >= 2`, distinct `source`/`sink < num_nodes`, and finite nonnegative capacities.
#[verified_engine::verified(alloc_ok = "output_container")]
pub fn solve_min_cost_flow(
    num_nodes: usize,
    arcs: &[MinCostFlowArc],
    source: usize,
    sink: usize,
    target_flow: f64,
    scratch: &mut OrScratch,
) -> Result<MinCostFlowSolution, NetworkFlowError> {
    let mut arc_flows = vec![0.0; arcs.len()];
    let summary = solve_min_cost_flow_in_place(
        num_nodes,
        arcs,
        source,
        sink,
        target_flow,
        &mut arc_flows,
        scratch,
    )?;
    Ok(MinCostFlowSolution {
        total_flow: summary.total_flow,
        total_cost: summary.total_cost,
        arc_flows,
    })
}
