// [cite:engine_graph]
//! Zero-allocation successive shortest-augmenting-path Minimum-Cost Maximum Flow with Johnson
//! potentials over [`CsrView`].

use crate::csr::{NO_VERTEX, validate_square_weighted, validate_vertex};
use crate::error::GraphError;
use crate::heap::IndexedMinHeap;
use crate::shortest_path::{validate_finite_weights, validate_non_negative_weights};
use math_memory::{ArenaLayout, SolverWorkspace};
use math_scalars::csr::CsrView;

const FLOW_EPS: f64 = 1e-12;

/// Summary returned by [`min_cost_max_flow_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MinCostFlowResult {
    /// Total flow routed from `source` to `sink`.
    pub total_flow: f64,
    /// Minimum total cost $\sum_e c(e) f(e)$ for the routed flow.
    pub total_cost: f64,
}

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`min_cost_max_flow_into`]
/// on a graph with `num_nodes` vertices and `num_edges` CSR non-zeros.
#[inline]
#[must_use]
pub fn min_cost_flow_workspace_bytes(num_nodes: usize, num_edges: usize) -> usize {
    let Some(half_edges) = num_edges.checked_mul(2) else {
        return usize::MAX;
    };
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(half_edges).is_ok()
        && layout.reserve::<usize>(half_edges).is_ok()
        && layout.reserve::<f64>(half_edges).is_ok()
        && layout.reserve::<f64>(half_edges).is_ok()
        && layout.reserve::<f64>(num_nodes).is_ok()
        && layout.reserve::<f64>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<f64>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

struct CostResidualNet<'a> {
    head: &'a mut [usize],
    to: &'a mut [usize],
    next: &'a mut [usize],
    cap: &'a mut [f64],
    cost: &'a mut [f64],
}

impl CostResidualNet<'_> {
    fn build(&mut self, capacity: CsrView<'_, f64>, costs: &[f64], n: usize) {
        self.head[..n].fill(NO_VERTEX);
        let mut edge_idx = 0usize;
        let mut csr_idx = 0usize;
        for u in 0..n {
            let (cols, caps) = capacity.row_entries(u);
            for (&v, &c) in cols.iter().zip(caps.iter()) {
                let w = costs[csr_idx];
                csr_idx += 1;
                let fwd = edge_idx;
                let rev = edge_idx + 1;
                self.to[fwd] = v;
                self.cap[fwd] = c;
                self.cost[fwd] = w;
                self.next[fwd] = self.head[u];
                self.head[u] = fwd;

                self.to[rev] = u;
                self.cap[rev] = 0.0;
                self.cost[rev] = -w;
                self.next[rev] = self.head[v];
                self.head[v] = rev;

                edge_idx += 2;
            }
        }
    }

    fn init_potentials_bellman_ford(
        &self,
        n: usize,
        source: usize,
        pi: &mut [f64],
    ) -> Result<(), GraphError> {
        pi[..n].fill(f64::INFINITY);
        pi[source] = 0.0;
        for iter in 0..n {
            let mut changed = false;
            for u in 0..n {
                if !pi[u].is_finite() {
                    continue;
                }
                let mut e = self.head[u];
                while e != NO_VERTEX {
                    if self.cap[e] > FLOW_EPS {
                        let v = self.to[e];
                        let cand = pi[u] + self.cost[e];
                        if !cand.is_finite() {
                            return Err(GraphError::NumericalInstability {
                                reason: "min-cost flow potential overflowed finite f64 range",
                            });
                        }
                        if cand + 1e-14 < pi[v] {
                            if iter + 1 == n {
                                return Err(GraphError::NegativeCycle);
                            }
                            pi[v] = cand;
                            changed = true;
                        }
                    }
                    e = self.next[e];
                }
            }
            if !changed {
                break;
            }
        }
        for p in &mut pi[..n] {
            if !p.is_finite() {
                *p = 0.0;
            }
        }
        Ok(())
    }
}

struct PathScratch<'a> {
    dist: &'a mut [f64],
    prev_node: &'a mut [usize],
    prev_edge: &'a mut [usize],
}

impl CostResidualNet<'_> {
    fn shortest_augmenting_path(
        &self,
        n: usize,
        source: usize,
        sink: usize,
        pi: &[f64],
        path: &mut PathScratch<'_>,
        heap: &mut IndexedMinHeap<'_>,
    ) -> Result<bool, GraphError> {
        path.dist[..n].fill(f64::INFINITY);
        path.prev_node[..n].fill(NO_VERTEX);
        path.prev_edge[..n].fill(NO_VERTEX);
        heap.clear();

        path.dist[source] = 0.0;
        heap.push_or_decrease(source, 0.0);

        while let Some((u, du)) = heap.pop_min() {
            if du > path.dist[u] {
                continue;
            }
            let mut e = self.head[u];
            while e != NO_VERTEX {
                if self.cap[e] > FLOW_EPS {
                    let v = self.to[e];
                    let raw_rc = self.cost[e] + pi[u] - pi[v];
                    let cand = du + raw_rc.max(0.0);
                    if !raw_rc.is_finite() || !cand.is_finite() {
                        return Err(GraphError::NumericalInstability {
                            reason: "min-cost flow reduced cost or distance overflowed finite f64 range",
                        });
                    }
                    if cand + 1e-14 < path.dist[v] {
                        path.dist[v] = cand;
                        path.prev_node[v] = u;
                        path.prev_edge[v] = e;
                        heap.push_or_decrease(v, cand);
                    }
                }
                e = self.next[e];
            }
        }
        Ok(path.dist[sink].is_finite())
    }

    fn augment_along_path(
        &mut self,
        source: usize,
        sink: usize,
        limit: f64,
        prev_node: &[usize],
        prev_edge: &[usize],
    ) -> (f64, f64) {
        let mut push = limit;
        let mut v = sink;
        while v != source {
            let e = prev_edge[v];
            push = push.min(self.cap[e]);
            v = prev_node[v];
        }
        let mut path_cost = 0.0_f64;
        v = sink;
        while v != source {
            let e = prev_edge[v];
            self.cap[e] -= push;
            self.cap[e ^ 1] += push;
            path_cost += push * self.cost[e];
            v = prev_node[v];
        }
        (push, path_cost)
    }
}

/// Computes Minimum-Cost Maximum Flow $\min \sum_e c(e) f(e)$ subject to $0 \le f(e) \le u(e)$ via
/// successive shortest augmenting paths with Johnson potentials and indexed Dijkstra.
///
/// If `max_flow_limit` is `Some(cap)`, routes at most `cap` units of flow; otherwise routes maximum flow.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Reduced costs $c_\pi(u, v) = c(u, v) + \pi(u) - \pi(v) \ge 0$ preserve Dijkstra optimality;
/// negative initial costs trigger Bellman-Ford potential initialization with negative-cycle detection.
///
/// # Domain of Validity
/// `capacity` must be square with finite non-negative capacities, `cost.len() == capacity.nnz()`
/// with finite costs, `source < nrows`, `sink < nrows`, and `max_flow_limit` (if `Some`) finite and `>= 0.0`.
#[verified_engine::verified]
pub fn min_cost_max_flow_into(
    capacity: CsrView<'_, f64>,
    cost: &[f64],
    source: usize,
    sink: usize,
    max_flow_limit: Option<f64>,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<MinCostFlowResult, GraphError> {
    let n = validate_square_weighted(capacity)?;
    validate_vertex(source, n)?;
    validate_vertex(sink, n)?;
    if cost.len() != capacity.nnz() {
        return Err(GraphError::DimensionMismatch {
            expected: capacity.nnz(),
            actual: cost.len(),
        });
    }
    validate_non_negative_weights(capacity.values())?;
    validate_finite_weights(cost)?;
    let limit = match max_flow_limit {
        Some(v) if !v.is_finite() || v < 0.0 => {
            return Err(GraphError::InvalidParameter {
                name: "max_flow_limit",
                value: v,
            });
        }
        Some(v) => v,
        None => f64::INFINITY,
    };
    if source == sink || limit <= FLOW_EPS {
        return Ok(MinCostFlowResult {
            total_flow: 0.0,
            total_cost: 0.0,
        });
    }

    let half_edges = capacity
        .nnz()
        .checked_mul(2)
        .ok_or(GraphError::DimensionMismatch {
            expected: usize::MAX,
            actual: capacity.nnz(),
        })?;
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let mut net = CostResidualNet {
        head: cur.alloc_slice::<usize>(n)?,
        to: cur.alloc_slice::<usize>(half_edges)?,
        next: cur.alloc_slice::<usize>(half_edges)?,
        cap: cur.alloc_slice::<f64>(half_edges)?,
        cost: cur.alloc_slice::<f64>(half_edges)?,
    };
    let pi = cur.alloc_slice::<f64>(n)?;
    let mut path = PathScratch {
        dist: cur.alloc_slice::<f64>(n)?,
        prev_node: cur.alloc_slice::<usize>(n)?,
        prev_edge: cur.alloc_slice::<usize>(n)?,
    };
    let heap_keys = cur.alloc_slice::<f64>(n)?;
    let heap_nodes = cur.alloc_slice::<usize>(n)?;
    let heap_pos = cur.alloc_slice::<usize>(n)?;
    let mut heap = IndexedMinHeap::new(heap_keys, heap_nodes, heap_pos);

    net.build(capacity, cost, n);
    if cost.iter().any(|&c| c < 0.0) {
        net.init_potentials_bellman_ford(n, source, pi)?;
    }

    let mut total_flow = 0.0_f64;
    let mut total_cost = 0.0_f64;
    while total_flow + FLOW_EPS < limit
        && net.shortest_augmenting_path(n, source, sink, pi, &mut path, &mut heap)?
    {
        for (p, &d) in pi.iter_mut().zip(path.dist.iter()) {
            if d.is_finite() {
                let next_p = *p + d;
                if !next_p.is_finite() {
                    return Err(GraphError::NumericalInstability {
                        reason: "min-cost flow potential update overflowed finite f64 range",
                    });
                }
                *p = next_p;
            }
        }
        let rem = limit - total_flow;
        let (pushed, delta_cost) =
            net.augment_along_path(source, sink, rem, path.prev_node, path.prev_edge);
        if pushed <= FLOW_EPS {
            break;
        }
        total_flow += pushed;
        total_cost += delta_cost;
    }
    Ok(MinCostFlowResult {
        total_flow,
        total_cost,
    })
}
