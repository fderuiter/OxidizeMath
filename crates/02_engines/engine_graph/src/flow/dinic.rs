// [cite:engine_graph]
//! Zero-allocation Dinic blocking-flow maximum flow ($O(|V|^2 |E|)$ general,
//! $O(|E|\sqrt{|V|})$ unit networks) over [`CsrView`].

use crate::csr::{NO_VERTEX, validate_output_len, validate_square_weighted, validate_vertex};
use crate::error::GraphError;
use crate::shortest_path::validate_non_negative_weights;
use math_memory::{ArenaLayout, SolverWorkspace};
use math_scalars::csr::CsrView;

const FLOW_EPS: f64 = 1e-12;

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`dinic_max_flow_into`]
/// on a graph with `num_nodes` vertices and `num_edges` CSR non-zeros.
#[inline]
#[must_use]
pub fn dinic_workspace_bytes(num_nodes: usize, num_edges: usize) -> usize {
    let Some(half_edges) = num_edges.checked_mul(2) else {
        return usize::MAX;
    };
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(half_edges).is_ok()
        && layout.reserve::<usize>(half_edges).is_ok()
        && layout.reserve::<f64>(half_edges).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<f64>(num_nodes).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

struct ResidualNet<'a> {
    head: &'a mut [usize],
    to: &'a mut [usize],
    next: &'a mut [usize],
    cap: &'a mut [f64],
}

impl ResidualNet<'_> {
    fn build_from_csr(&mut self, graph: CsrView<'_, f64>, n: usize) {
        self.head[..n].fill(NO_VERTEX);
        let mut edge_idx = 0usize;
        for u in 0..n {
            let (cols, vals) = graph.row_entries(u);
            for (&v, &c) in cols.iter().zip(vals.iter()) {
                let fwd = edge_idx;
                let rev = edge_idx + 1;
                self.to[fwd] = v;
                self.cap[fwd] = c;
                self.next[fwd] = self.head[u];
                self.head[u] = fwd;

                self.to[rev] = u;
                self.cap[rev] = 0.0;
                self.next[rev] = self.head[v];
                self.head[v] = rev;

                edge_idx += 2;
            }
        }
    }

    fn build_level_graph(
        &self,
        n: usize,
        source: usize,
        sink: usize,
        level: &mut [usize],
        queue: &mut [usize],
    ) -> bool {
        level[..n].fill(NO_VERTEX);
        level[source] = 0;
        queue[0] = source;
        let mut qh = 0usize;
        let mut qt = 1usize;
        while qh < qt {
            let u = queue[qh];
            qh += 1;
            let next_lvl = level[u] + 1;
            let mut e = self.head[u];
            while e != NO_VERTEX {
                let v = self.to[e];
                if self.cap[e] > FLOW_EPS && level[v] == NO_VERTEX {
                    level[v] = next_lvl;
                    queue[qt] = v;
                    qt += 1;
                }
                e = self.next[e];
            }
        }
        level[sink] != NO_VERTEX
    }
}

struct DinicStack<'a> {
    node: &'a mut [usize],
    edge: &'a mut [usize],
    flow: &'a mut [f64],
}

impl ResidualNet<'_> {
    fn find_augmenting_path(
        &mut self,
        source: usize,
        sink: usize,
        level: &[usize],
        iter: &mut [usize],
        stack: &mut DinicStack<'_>,
    ) -> f64 {
        stack.node[0] = source;
        stack.edge[0] = NO_VERTEX;
        stack.flow[0] = f64::INFINITY;
        let mut depth = 1usize;

        while depth > 0 {
            let top = depth - 1;
            let u = stack.node[top];
            if u == sink {
                let pushed = stack.flow[top];
                for &e in &stack.edge[1..depth] {
                    self.cap[e] -= pushed;
                    self.cap[e ^ 1] += pushed;
                }
                return pushed;
            }
            let mut advanced = false;
            while iter[u] != NO_VERTEX {
                let e = iter[u];
                let v = self.to[e];
                if self.cap[e] > FLOW_EPS && level[v] == level[u] + 1 {
                    stack.node[depth] = v;
                    stack.edge[depth] = e;
                    stack.flow[depth] = stack.flow[top].min(self.cap[e]);
                    depth += 1;
                    advanced = true;
                    break;
                }
                iter[u] = self.next[e];
            }
            if !advanced {
                depth -= 1;
                if depth > 0 {
                    let prev_u = stack.node[depth - 1];
                    if iter[prev_u] != NO_VERTEX {
                        iter[prev_u] = self.next[iter[prev_u]];
                    }
                }
            }
        }
        0.0
    }
}

/// Computes the maximum $s$-$t$ flow $\max \sum_{e \in \delta^+(s)} f(e)$ via Dinic's layered
/// blocking-flow algorithm in $O(|V|^2 |E|)$ general time ($O(|E|\sqrt{|V|})$ on unit networks)
/// with zero heap allocations.
///
/// If `flow_out` is `Some(buf)`, writes the final flow along each input CSR edge `0..graph.nnz()`.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Current-arc pointers (`iter`) prevent re-scanning saturated edges within each BFS phase;
/// residual tolerance `1e-12` guards against floating-point underflow loops.
///
/// # Domain of Validity
/// `graph` must be square with finite non-negative capacities, `source < nrows`, `sink < nrows`,
/// and `flow_out` (if provided) must have length at least `graph.nnz()`.
#[verified_engine::verified]
pub fn dinic_max_flow_into(
    graph: CsrView<'_, f64>,
    source: usize,
    sink: usize,
    flow_out: Option<&mut [f64]>,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<f64, GraphError> {
    let n = validate_square_weighted(graph)?;
    validate_vertex(source, n)?;
    validate_vertex(sink, n)?;
    validate_non_negative_weights(graph.values())?;
    let m = graph.nnz();
    if let Some(ref buf) = flow_out {
        validate_output_len(buf.len(), m)?;
    }
    if source == sink {
        if let Some(buf) = flow_out {
            buf[..m].fill(0.0);
        }
        return Ok(0.0);
    }

    let half_edges = m.checked_mul(2).ok_or(GraphError::DimensionMismatch {
        expected: usize::MAX,
        actual: m,
    })?;
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let mut net = ResidualNet {
        head: cur.alloc_slice::<usize>(n)?,
        to: cur.alloc_slice::<usize>(half_edges)?,
        next: cur.alloc_slice::<usize>(half_edges)?,
        cap: cur.alloc_slice::<f64>(half_edges)?,
    };
    let level = cur.alloc_slice::<usize>(n)?;
    let queue = cur.alloc_slice::<usize>(n)?;
    let iter = cur.alloc_slice::<usize>(n)?;
    let mut stack = DinicStack {
        node: cur.alloc_slice::<usize>(n)?,
        edge: cur.alloc_slice::<usize>(n)?,
        flow: cur.alloc_slice::<f64>(n)?,
    };

    net.build_from_csr(graph, n);
    let mut total_flow = 0.0_f64;
    while net.build_level_graph(n, source, sink, level, queue) {
        iter[..n].copy_from_slice(&net.head[..n]);
        loop {
            let pushed = net.find_augmenting_path(source, sink, level, iter, &mut stack);
            if pushed <= FLOW_EPS {
                break;
            }
            total_flow += pushed;
        }
    }
    if let Some(buf) = flow_out {
        for (k, out_slot) in buf[..m].iter_mut().enumerate() {
            *out_slot = net.cap[2 * k + 1];
        }
    }
    Ok(total_flow)
}
