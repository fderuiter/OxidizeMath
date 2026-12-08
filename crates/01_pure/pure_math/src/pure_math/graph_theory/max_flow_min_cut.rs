//! Preallocated zero-allocation Edmonds-Karp `s-t` maximum-flow and minimum-cut solver.

use super::error::GraphTheoryError;
use math_memory::{ArenaRegion, OwnedByteArena};
use math_scalars::csr_prefix_sum_and_cursors;

/// Summary of a single shortest augmenting path step discovered by Edmonds-Karp BFS.
#[derive(Clone, Debug, PartialEq)]
pub struct AugmentingPathStep {
    /// Vertex sequence `[source, ..., sink]` along the augmenting path.
    pub nodes: Vec<usize>,
    /// Indices into the input edge slice traversed along the path.
    pub edge_indices: Vec<usize>,
    /// Bottleneck flow `> 0` pushed along this augmenting path.
    pub bottleneck: f64,
    /// Cumulative `s-t` flow after applying this augmentation.
    pub cumulative_flow: f64,
}

/// Zero-allocation scalar summary returned by [`solve_max_flow_min_cut_in_place`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaxFlowSummary {
    /// Total maximum `s -> t` flow value.
    pub max_flow: f64,
    /// Total capacity of edges crossing the `s-t` minimum cut `(S, T)` (equals `max_flow`).
    pub min_cut_capacity: f64,
    /// Number of augmenting path iterations executed.
    pub augmenting_steps: usize,
}

/// Complete maximum-flow, minimum-cut partition, and augmenting-path trace for visualization.
#[derive(Clone, Debug, PartialEq)]
pub struct MaxFlowMinCutResult {
    /// Maximum `s -> t` flow value.
    pub max_flow: f64,
    /// Capacity of the `s-t` minimum cut `(S, T)`.
    pub min_cut_capacity: f64,
    /// Signed net flow per input edge (`> 0` flows `u -> v`, `< 0` flows `v -> u` on undirected edges).
    pub edge_flows: Vec<f64>,
    /// Boolean mask of length `vertex_count`: `true` if vertex belongs to source side `S` of the min-cut.
    pub source_side_mask: Vec<bool>,
    /// Indices into the input edge slice that cross the minimum cut between `S` and `T = V \ S`.
    pub cut_edge_indices: Vec<usize>,
    /// Ordered Edmonds-Karp augmenting paths from initial zero flow to optimality.
    pub steps: Vec<AugmentingPathStep>,
}

/// Preallocated CSR residual-network workspace for zero-allocation Edmonds-Karp execution.
#[derive(Clone, Debug, Default)]
pub struct EdmondsKarpScratch {
    num_nodes: usize,
    num_edges: usize,
    directed: bool,
    arena: OwnedByteArena,
    edge_u: ArenaRegion<usize>,
    edge_v: ArenaRegion<usize>,
    edge_cap: ArenaRegion<f64>,
    head_offsets: ArenaRegion<usize>,
    csr_arcs: ArenaRegion<usize>,
    write_cursor: ArenaRegion<usize>,
    residual: ArenaRegion<f64>,
    bfs_queue: ArenaRegion<usize>,
    parent_arc: ArenaRegion<usize>,
}

impl EdmondsKarpScratch {
    /// Preallocates workspace buffers for graphs up to `max_nodes` vertices and `max_edges` edges.
    #[must_use]
    #[verified_engine::verified(alloc_ok = "workspace_constructor")]
    pub fn with_capacity(max_nodes: usize, max_edges: usize) -> Self {
        let arena = EdmondsKarpRegions::plan(max_nodes, max_edges)
            .map_or_else(OwnedByteArena::new, |r| {
                OwnedByteArena::with_capacity(r.layout.total_bytes())
            });
        Self {
            arena,
            ..Self::default()
        }
    }

    /// Validates and loads `edges` (`(u, v, capacity)`) into the CSR residual layout.
    ///
    /// Call this setup method once per topology; subsequent [`solve_max_flow_min_cut_in_place`] calls
    /// perform zero heap allocations.
    #[verified_engine::verified(alloc_ok = "workspace_prepare")]
    pub fn prepare(
        &mut self,
        vertex_count: usize,
        edges: &[(usize, usize, f64)],
        directed: bool,
    ) -> Result<(), GraphTheoryError> {
        validate_flow_edges(vertex_count, edges)?;
        let regions = EdmondsKarpRegions::plan(vertex_count, edges.len()).ok_or(
            GraphTheoryError::EdgeLimitExceeded {
                count: edges.len(),
                max: usize::MAX / 2,
            },
        )?;
        self.num_nodes = vertex_count;
        self.num_edges = edges.len();
        self.directed = directed;
        self.arena.ensure_layout(&regions.layout);
        self.edge_u = regions.edge_u;
        self.edge_v = regions.edge_v;
        self.edge_cap = regions.edge_cap;
        self.head_offsets = regions.head_offsets;
        self.csr_arcs = regions.csr_arcs;
        self.write_cursor = regions.write_cursor;
        self.residual = regions.residual;
        self.bfs_queue = regions.bfs_queue;
        self.parent_arc = regions.parent_arc;
        self.populate_csr(edges);
        Ok(())
    }

    #[verified_engine::verified]
    fn populate_csr(&mut self, edges: &[(usize, usize, f64)]) {
        let mut cur = self.arena.raw_cursor();
        let edge_u = cur.region_mut(self.edge_u);
        let edge_v = cur.region_mut(self.edge_v);
        let edge_cap = cur.region_mut(self.edge_cap);
        let head_offsets = cur.region_mut(self.head_offsets);
        let csr_arcs = cur.region_mut(self.csr_arcs);
        let write_cursor = cur.region_mut(self.write_cursor);
        let residual = cur.region_mut(self.residual);
        let bfs_queue = cur.region_mut(self.bfs_queue);
        let parent_arc = cur.region_mut(self.parent_arc);

        head_offsets.fill(0);
        csr_arcs.fill(0);
        residual.fill(0.0);
        bfs_queue.fill(0);
        parent_arc.fill(usize::MAX);

        for (e, &(u, v, cap)) in edges.iter().enumerate() {
            edge_u[e] = u;
            edge_v[e] = v;
            edge_cap[e] = cap;
            if u != v {
                head_offsets[u + 1] += 1;
                head_offsets[v + 1] += 1;
            }
        }
        csr_prefix_sum_and_cursors(head_offsets, write_cursor);
        for e in 0..self.num_edges {
            let (u, v) = (edge_u[e], edge_v[e]);
            if u != v {
                let pos_u = write_cursor[u];
                csr_arcs[pos_u] = 2 * e;
                write_cursor[u] = pos_u + 1;
                let pos_v = write_cursor[v];
                csr_arcs[pos_v] = 2 * e + 1;
                write_cursor[v] = pos_v + 1;
            }
        }
    }

    #[verified_engine::verified]
    fn reset_residuals(&mut self) {
        let mut cur = self.arena.raw_cursor();
        let edge_u = cur.region_mut(self.edge_u);
        let edge_v = cur.region_mut(self.edge_v);
        let edge_cap = cur.region_mut(self.edge_cap);
        let _ = cur.region_mut(self.head_offsets);
        let _ = cur.region_mut(self.csr_arcs);
        let _ = cur.region_mut(self.write_cursor);
        let residual = cur.region_mut(self.residual);
        for e in 0..self.num_edges {
            let cap = if edge_u[e] == edge_v[e] {
                0.0
            } else {
                edge_cap[e]
            };
            residual[2 * e] = cap;
            residual[2 * e + 1] = if self.directed { 0.0 } else { cap };
        }
    }

    #[inline]
    pub(super) fn edge_u_slice(&self) -> &[usize] {
        self.arena.region_slice(self.edge_u)
    }

    #[inline]
    pub(super) fn edge_v_slice(&self) -> &[usize] {
        self.arena.region_slice(self.edge_v)
    }

    #[inline]
    pub(super) fn parent_arc_slice(&self) -> &[usize] {
        self.arena.region_slice(self.parent_arc)
    }

    #[verified_engine::verified]
    pub(super) fn arc_endpoints(&self, arc: usize) -> (usize, usize) {
        let edge_idx = arc / 2;
        let eu = self.edge_u_slice();
        let ev = self.edge_v_slice();
        if arc.is_multiple_of(2) {
            (eu[edge_idx], ev[edge_idx])
        } else {
            (ev[edge_idx], eu[edge_idx])
        }
    }

    #[verified_engine::verified]
    fn bfs_shortest_augmenting(&mut self, source: usize, sink: usize) -> bool {
        let mut cur = self.arena.raw_cursor();
        let edge_u = cur.region_mut(self.edge_u);
        let edge_v = cur.region_mut(self.edge_v);
        let _ = cur.region_mut(self.edge_cap);
        let head_offsets = cur.region_mut(self.head_offsets);
        let csr_arcs = cur.region_mut(self.csr_arcs);
        let _ = cur.region_mut(self.write_cursor);
        let residual = cur.region_mut(self.residual);
        let bfs_queue = cur.region_mut(self.bfs_queue);
        let parent_arc = cur.region_mut(self.parent_arc);

        parent_arc.fill(usize::MAX);
        parent_arc[source] = usize::MAX - 1;
        bfs_queue[0] = source;
        let (mut head, mut tail) = (0usize, 1usize);
        while head < tail {
            let u = bfs_queue[head];
            head += 1;
            if u == sink {
                return true;
            }
            for &arc in &csr_arcs[head_offsets[u]..head_offsets[u + 1]] {
                let v = if arc.is_multiple_of(2) {
                    edge_v[arc / 2]
                } else {
                    edge_u[arc / 2]
                };
                if parent_arc[v] == usize::MAX && residual[arc] > 0.0 {
                    parent_arc[v] = arc;
                    bfs_queue[tail] = v;
                    tail += 1;
                }
            }
        }
        false
    }

    #[verified_engine::verified]
    fn augment_along_parent(&mut self, source: usize, sink: usize) -> f64 {
        let mut cur_raw = self.arena.raw_cursor();
        let edge_u = cur_raw.region_mut(self.edge_u);
        let edge_v = cur_raw.region_mut(self.edge_v);
        let _ = cur_raw.region_mut(self.edge_cap);
        let _ = cur_raw.region_mut(self.head_offsets);
        let _ = cur_raw.region_mut(self.csr_arcs);
        let _ = cur_raw.region_mut(self.write_cursor);
        let residual = cur_raw.region_mut(self.residual);
        let _ = cur_raw.region_mut(self.bfs_queue);
        let parent_arc = cur_raw.region_mut(self.parent_arc);

        let mut bottleneck = f64::INFINITY;
        let (mut cur, mut guard) = (sink, 0usize);
        while cur != source && guard < self.num_nodes {
            let arc = parent_arc[cur];
            bottleneck = bottleneck.min(residual[arc]);
            cur = if arc.is_multiple_of(2) {
                edge_u[arc / 2]
            } else {
                edge_v[arc / 2]
            };
            guard += 1;
        }
        cur = sink;
        guard = 0;
        while cur != source && guard < self.num_nodes {
            let arc = parent_arc[cur];
            let rem = residual[arc] - bottleneck;
            residual[arc] = if rem > 0.0 { rem } else { 0.0 };
            residual[arc ^ 1] += bottleneck;
            cur = if arc.is_multiple_of(2) {
                edge_u[arc / 2]
            } else {
                edge_v[arc / 2]
            };
            guard += 1;
        }
        bottleneck
    }

    #[verified_engine::verified]
    fn mark_reachable_cut(&mut self, source: usize, out_source_side: &mut [bool]) {
        let mut cur_raw = self.arena.raw_cursor();
        let edge_u = cur_raw.region_mut(self.edge_u);
        let edge_v = cur_raw.region_mut(self.edge_v);
        let _ = cur_raw.region_mut(self.edge_cap);
        let head_offsets = cur_raw.region_mut(self.head_offsets);
        let csr_arcs = cur_raw.region_mut(self.csr_arcs);
        let _ = cur_raw.region_mut(self.write_cursor);
        let residual = cur_raw.region_mut(self.residual);
        let bfs_queue = cur_raw.region_mut(self.bfs_queue);

        out_source_side.fill(false);
        out_source_side[source] = true;
        bfs_queue[0] = source;
        let (mut head, mut tail) = (0usize, 1usize);
        while head < tail {
            let u = bfs_queue[head];
            head += 1;
            for &arc in &csr_arcs[head_offsets[u]..head_offsets[u + 1]] {
                let v = if arc.is_multiple_of(2) {
                    edge_v[arc / 2]
                } else {
                    edge_u[arc / 2]
                };
                if !out_source_side[v] && residual[arc] > 0.0 {
                    out_source_side[v] = true;
                    bfs_queue[tail] = v;
                    tail += 1;
                }
            }
        }
    }
}

#[verified_engine::verified]
fn validate_flow_edges(
    vertex_count: usize,
    edges: &[(usize, usize, f64)],
) -> Result<(), GraphTheoryError> {
    let mut i = 0usize;
    while i < edges.len() {
        let (u, v, cap) = edges[i];
        if u >= vertex_count {
            return Err(GraphTheoryError::InvalidTerminal {
                node: u,
                vertex_count,
            });
        }
        if v >= vertex_count {
            return Err(GraphTheoryError::InvalidTerminal {
                node: v,
                vertex_count,
            });
        }
        if !cap.is_finite() || cap < 0.0 {
            return Err(GraphTheoryError::InvalidCapacity {
                edge_index: i,
                value: cap,
            });
        }
        i += 1;
    }
    Ok(())
}

/// Solves `s-t` max-flow and min-cut $\max_f |f| = \min_{(S,T)} \sum_{u \in S,\, v \in T} c(u, v)$ in-place using preallocated `scratch` with zero heap allocations.
///
/// Reference: Edmonds & Karp (1972), DOI: 10.1145/321694.321699; [`docs/math_specs/pure_math.md`](../../../../../../docs/math_specs/pure_math.md).
///
/// # Stability
/// Shortest-hop BFS residual augmentation terminates in at most $O(|V||E|)$ augmentations ($O(|V||E|^2)$ time) even on irrational real capacities without pathological Ford-Fulkerson cycling.
///
/// # Domain of Validity
/// Requires distinct `source != sink` with `source, sink < |V|`, finite non-negative edge capacities $c(e) \ge 0$, `out_edge_flows.len() == |E|`, and `out_source_side.len() == |V|`.
///
/// # Examples
/// ```rust
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::pure_math::graph_theory::max_flow_min_cut::{
///     EdmondsKarpScratch, solve_max_flow_min_cut_in_place,
/// };
///
/// let edges = [(0, 1, 3.0), (0, 2, 2.0), (1, 2, 1.0), (1, 3, 2.0), (2, 3, 4.0)];
/// let mut scratch = EdmondsKarpScratch::with_capacity(4, 5);
/// scratch.prepare(4, &edges, true)?;
/// let mut flows = [0.0; 5];
/// let mut cut_side = [false; 4];
/// let summary = solve_max_flow_min_cut_in_place(&mut scratch, 0, 3, &mut flows, &mut cut_side)?;
/// assert!((summary.max_flow - 5.0).abs() < 1e-9);
/// assert!((summary.max_flow - summary.min_cut_capacity).abs() < 1e-9);
/// # Ok::<(), math_explorer::error::Error>(())
/// ```
#[verified_engine::verified]
pub fn solve_max_flow_min_cut_in_place(
    scratch: &mut EdmondsKarpScratch,
    source: usize,
    sink: usize,
    out_edge_flows: &mut [f64],
    out_source_side: &mut [bool],
) -> Result<MaxFlowSummary, GraphTheoryError> {
    validate_in_place_buffers(scratch, source, sink, out_edge_flows, out_source_side)?;
    scratch.reset_residuals();
    let max_augmentations = scratch.num_nodes.saturating_mul(scratch.num_edges).max(1) + 1;
    let mut total_flow = 0.0;
    let mut steps = 0usize;
    while steps < max_augmentations && scratch.bfs_shortest_augmenting(source, sink) {
        total_flow += scratch.augment_along_parent(source, sink);
        steps += 1;
    }
    scratch.mark_reachable_cut(source, out_source_side);
    let min_cut_capacity = extract_flows_and_cut_capacity(scratch, out_source_side, out_edge_flows);
    Ok(MaxFlowSummary {
        max_flow: total_flow,
        min_cut_capacity,
        augmenting_steps: steps,
    })
}

/// Computes `s-t` maximum flow, minimum-cut partition `(S, T)`, and augmenting-path steps.
///
/// # Examples
/// ```rust
/// # use pure_math::__doctest_facade as math_explorer;
/// use math_explorer::pure_math::graph_theory::max_flow_min_cut::max_flow_min_cut;
///
/// let edges = [(0, 1, 10.0), (0, 2, 5.0), (1, 2, 15.0), (1, 3, 5.0), (2, 3, 10.0)];
/// let result = max_flow_min_cut(4, &edges, 0, 3, true)?;
/// assert!((result.max_flow - 15.0).abs() < 1e-9);
/// assert!((result.min_cut_capacity - 15.0).abs() < 1e-9);
/// # Ok::<(), math_explorer::error::Error>(())
/// ```
#[verified_engine::verified(alloc_ok = "batch_alloc")]
pub fn max_flow_min_cut(
    vertex_count: usize,
    edges: &[(usize, usize, f64)],
    source: usize,
    sink: usize,
    directed: bool,
) -> Result<MaxFlowMinCutResult, GraphTheoryError> {
    let mut scratch = EdmondsKarpScratch::with_capacity(vertex_count, edges.len());
    scratch.prepare(vertex_count, edges, directed)?;
    let mut edge_flows = vec![0.0; edges.len()];
    let mut source_side_mask = vec![false; vertex_count];
    validate_in_place_buffers(&scratch, source, sink, &edge_flows, &source_side_mask)?;
    scratch.reset_residuals();

    let max_augmentations = scratch.num_nodes.saturating_mul(scratch.num_edges).max(1) + 1;
    let mut total_flow = 0.0;
    let mut steps = Vec::new();
    let mut iter = 0usize;
    while iter < max_augmentations && scratch.bfs_shortest_augmenting(source, sink) {
        let (nodes, edge_indices) = reconstruct_augmenting_path(&scratch, source, sink);
        let bottleneck = scratch.augment_along_parent(source, sink);
        total_flow += bottleneck;
        steps.push(AugmentingPathStep {
            nodes,
            edge_indices,
            bottleneck,
            cumulative_flow: total_flow,
        });
        iter += 1;
    }
    scratch.mark_reachable_cut(source, &mut source_side_mask);
    let min_cut_capacity =
        extract_flows_and_cut_capacity(&scratch, &source_side_mask, &mut edge_flows);
    let cut_edge_indices = collect_cut_edges(&scratch, &source_side_mask);
    Ok(MaxFlowMinCutResult {
        max_flow: total_flow,
        min_cut_capacity,
        edge_flows,
        source_side_mask,
        cut_edge_indices,
        steps,
    })
}

#[path = "max_flow_regions.rs"]
mod max_flow_regions;
use max_flow_regions::{
    EdmondsKarpRegions, extract_flows_and_cut_capacity, validate_in_place_buffers,
};

#[path = "max_flow_trace.rs"]
mod max_flow_trace;
use max_flow_trace::{collect_cut_edges, reconstruct_augmenting_path};

// [cite:graph_parameters_rust]
