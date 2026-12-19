// [cite:engine_graph]
//! Zero-allocation Kahn topological sort and iterative Tarjan lowlink bridge detection over
//! [`CsrStructureView`].

use crate::csr::{NO_VERTEX, validate_output_len, validate_square_structure};
use crate::error::GraphError;
use math_memory::{ArenaLayout, SolverWorkspace};
use math_scalars::csr::CsrStructureView;

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`topological_sort_into`]
/// on `num_nodes` vertices.
#[inline]
#[must_use]
pub fn topological_sort_workspace_bytes(num_nodes: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let ok =
        layout.reserve::<usize>(num_nodes).is_ok() && layout.reserve::<usize>(num_nodes).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`find_bridges_into`]
/// on `num_nodes` vertices.
#[inline]
#[must_use]
pub fn bridges_workspace_bytes(num_nodes: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<u8>(num_nodes).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

/// Computes a topological ordering of a Directed Acyclic Graph (DAG) via Kahn's algorithm in
/// $O(|V| + |E|)$ time with zero heap allocations.
///
/// Writes the ordering into `order[..n]` and returns `n`, or returns [`GraphError::CycleDetected`]
/// if the graph contains a directed cycle.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Deterministic FIFO queue ordering; detects all directed cycles including self-loops.
///
/// # Domain of Validity
/// `graph` must be square and `order.len() >= nrows`.
#[verified_engine::verified]
pub fn topological_sort_into(
    graph: CsrStructureView<'_>,
    order: &mut [usize],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, GraphError> {
    let n = validate_square_structure(graph)?;
    validate_output_len(order.len(), n)?;
    if n == 0 {
        return Ok(0);
    }

    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let indegree = cur.alloc_slice::<usize>(n)?;
    let queue = cur.alloc_slice::<usize>(n)?;

    for u in 0..n {
        for &v in graph.row_cols(u) {
            indegree[v] += 1;
        }
    }
    let mut qh = 0usize;
    let mut qt = 0usize;
    for (u, &deg) in indegree.iter().enumerate() {
        if deg == 0 {
            queue[qt] = u;
            qt += 1;
        }
    }
    let mut count = 0usize;
    while qh < qt {
        let u = queue[qh];
        qh += 1;
        order[count] = u;
        count += 1;
        for &v in graph.row_cols(u) {
            indegree[v] -= 1;
            if indegree[v] == 0 {
                queue[qt] = v;
                qt += 1;
            }
        }
    }
    if count != n {
        return Err(GraphError::CycleDetected);
    }
    Ok(count)
}

struct BridgeState<'a> {
    disc: &'a mut [usize],
    low: &'a mut [usize],
    parent: &'a mut [usize],
    call_node: &'a mut [usize],
    call_edge: &'a mut [usize],
    parent_skipped: &'a mut [u8],
    timer: usize,
    bridge_count: usize,
}

impl BridgeState<'_> {
    fn dfs_from(
        &mut self,
        graph: CsrStructureView<'_>,
        start: usize,
        bridges_out: &mut [(usize, usize)],
    ) -> Result<(), GraphError> {
        self.disc[start] = self.timer;
        self.low[start] = self.timer;
        self.timer += 1;
        self.parent[start] = NO_VERTEX;
        self.parent_skipped[start] = 0;

        self.call_node[0] = start;
        self.call_edge[0] = 0;
        let mut depth = 1usize;

        while depth > 0 {
            let top = depth - 1;
            let u = self.call_node[top];
            let neighbors = graph.row_cols(u);
            if self.call_edge[top] < neighbors.len() {
                let v = neighbors[self.call_edge[top]];
                self.call_edge[top] += 1;
                if v == u {
                    continue;
                }
                if v == self.parent[u] && self.parent_skipped[u] == 0 {
                    self.parent_skipped[u] = 1;
                    continue;
                }
                if self.disc[v] == NO_VERTEX {
                    self.disc[v] = self.timer;
                    self.low[v] = self.timer;
                    self.timer += 1;
                    self.parent[v] = u;
                    self.parent_skipped[v] = 0;
                    self.call_node[depth] = v;
                    self.call_edge[depth] = 0;
                    depth += 1;
                } else if self.disc[v] < self.low[u] {
                    self.low[u] = self.disc[v];
                }
            } else {
                depth -= 1;
                let p = self.parent[u];
                if p != NO_VERTEX {
                    if self.low[u] < self.low[p] {
                        self.low[p] = self.low[u];
                    }
                    if self.low[u] > self.disc[p] {
                        if self.bridge_count >= bridges_out.len() {
                            return Err(GraphError::InsufficientOutput {
                                required: self.bridge_count + 1,
                                available: bridges_out.len(),
                            });
                        }
                        let edge = if p < u { (p, u) } else { (u, p) };
                        bridges_out[self.bridge_count] = edge;
                        self.bridge_count += 1;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Finds all bridges (cut-edges) of an undirected CSR graph via iterative Tarjan lowlink DFS in
/// $O(|V| + |E|)$ time with zero heap allocations.
///
/// An edge $(p, u)$ is a bridge iff $\operatorname{low}(u) > \operatorname{disc}(p)$.
/// Handles parallel edges by skipping only the first return edge to the DFS parent.
/// Writes canonical `(min(u, v), max(u, v))` pairs into `bridges_out[..count]` and returns `count`.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Strictly iterative; handles disconnected graphs, self-loops, and parallel multiedges.
///
/// # Domain of Validity
/// `graph` must be a square symmetric undirected CSR adjacency structure.
#[verified_engine::verified]
pub fn find_bridges_into(
    graph: CsrStructureView<'_>,
    bridges_out: &mut [(usize, usize)],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, GraphError> {
    let n = validate_square_structure(graph)?;
    if n == 0 {
        return Ok(0);
    }

    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let disc = cur.alloc_slice::<usize>(n)?;
    let low = cur.alloc_slice::<usize>(n)?;
    let parent = cur.alloc_slice::<usize>(n)?;
    let call_node = cur.alloc_slice::<usize>(n)?;
    let call_edge = cur.alloc_slice::<usize>(n)?;
    let parent_skipped = cur.alloc_slice::<u8>(n)?;
    disc.fill(NO_VERTEX);

    let mut state = BridgeState {
        disc,
        low,
        parent,
        call_node,
        call_edge,
        parent_skipped,
        timer: 0,
        bridge_count: 0,
    };
    for v in 0..n {
        if state.disc[v] == NO_VERTEX {
            state.dfs_from(graph, v, bridges_out)?;
        }
    }
    Ok(state.bridge_count)
}
