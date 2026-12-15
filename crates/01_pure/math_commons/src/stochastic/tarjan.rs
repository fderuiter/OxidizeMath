//! Iterative zero-allocation `#![no_std]` Tarjan strongly connected component (SCC) kernel.
// [cite:math_commons]

use super::SccSummary;
use super::views::StochasticViews;
use crate::math_kernel::types::flatten_2d_index;
use math_memory::{ArenaError, ArenaLayout, FlagSlice, SolverWorkspace};

const UNVISITED: usize = usize::MAX;
const EDGE_REL_TOL: f64 = 1e-14;

/// Caller-owned output slices populated by [`tarjan_scc_with_workspace`].
#[derive(Debug)]
pub struct TarjanSccOutput<'a> {
    /// Component ID assigned to each vertex `0..num_nodes` (`len >= num_nodes`).
    pub component_id: &'a mut [usize],
    /// Flattened ascending-sorted member vertices for all discovered SCCs (`len >= num_nodes`).
    pub members: &'a mut [usize],
    /// Half-open `[start, end]` spans into `members` for each component `0..num_components` (`len >= num_nodes`).
    pub member_spans: &'a mut [[usize; 2]],
    /// Closed-sink flag (`true` iff no directed edge leaves the component) for `0..num_components` (`len >= num_nodes`).
    pub is_closed: &'a mut [bool],
}

struct TarjanScratch<'a, 'b> {
    index: &'a mut [usize],
    lowlink: &'a mut [usize],
    on_stack: &'a mut FlagSlice<'b>,
    tarjan_stack: &'a mut [usize],
    call_node: &'a mut [usize],
    call_next_edge: &'a mut [usize],
}

impl TarjanScratch<'_, '_> {
    fn reset(&mut self, n: usize) {
        self.index[..n].fill(UNVISITED);
        self.lowlink[..n].fill(0);
        self.on_stack.fill(false);
    }
}

struct TarjanCounters {
    next_index: usize,
    num_components: usize,
    tarjan_sp: usize,
    members_len: usize,
}

/// Returns the minimum aligned byte capacity required in a [`SolverWorkspace`] to run
/// [`tarjan_scc_with_workspace`] on a graph with `num_nodes` vertices.
#[must_use]
pub fn tarjan_scc_workspace_bytes(num_nodes: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve_flags(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

/// Runs zero-allocation iterative Tarjan SCC decomposition over `0..num_nodes` using directed
/// edge predicate `has_edge(u, v)`, writing component IDs, ascending-sorted member spans,
/// and closed-sink flags into `out` with scratch carved from `ws`.
///
/// # Errors
/// Returns [`ArenaError`] if `out` slices have fewer than `num_nodes` elements or `ws` lacks
/// sufficient aligned byte capacity (see [`tarjan_scc_workspace_bytes`]).
#[verified_engine::verified]
pub fn tarjan_scc_with_workspace<F>(
    num_nodes: usize,
    mut has_edge: F,
    out: &mut TarjanSccOutput<'_>,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<SccSummary, ArenaError>
where
    F: FnMut(usize, usize) -> bool,
{
    debug_assert!(num_nodes == 0 || out.component_id.len() >= num_nodes);
    if num_nodes == 0 {
        return Ok(SccSummary {
            num_components: 0,
            num_sink_components: 0,
            unique_sink_size: 0,
        });
    }
    let min_out = out
        .component_id
        .len()
        .min(out.members.len())
        .min(out.member_spans.len())
        .min(out.is_closed.len());
    if min_out < num_nodes {
        return Err(ArenaError::InsufficientBytes {
            required: num_nodes,
            available: min_out,
            align: core::mem::align_of::<usize>(),
        });
    }

    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let index = cur.alloc_slice::<usize>(num_nodes)?;
    let lowlink = cur.alloc_slice::<usize>(num_nodes)?;
    let mut on_stack = cur.alloc_flags(num_nodes)?;
    let tarjan_stack = cur.alloc_slice::<usize>(num_nodes)?;
    let call_node = cur.alloc_slice::<usize>(num_nodes)?;
    let call_next_edge = cur.alloc_slice::<usize>(num_nodes)?;
    let mut scratch = TarjanScratch {
        index,
        lowlink,
        on_stack: &mut on_stack,
        tarjan_stack,
        call_node,
        call_next_edge,
    };
    let num_components = run_tarjan_traversal(
        &mut scratch,
        num_nodes,
        &mut has_edge,
        &mut out.component_id[..num_nodes],
        Some((
            &mut out.members[..num_nodes],
            &mut out.member_spans[..num_nodes],
        )),
    );
    Ok(classify_sinks_slice(
        num_nodes,
        num_components,
        &out.component_id[..num_nodes],
        &mut out.is_closed[..num_components],
        &mut has_edge,
    ))
}

#[verified_engine::verified]
fn run_tarjan_traversal<F>(
    scratch: &mut TarjanScratch<'_, '_>,
    n: usize,
    has_edge: &mut F,
    component_id: &mut [usize],
    mut spans_out: Option<(&mut [usize], &mut [[usize; 2]])>,
) -> usize
where
    F: FnMut(usize, usize) -> bool,
{
    debug_assert!(n > 0 && component_id.len() >= n);
    scratch.reset(n);
    component_id[..n].fill(UNVISITED);
    let mut ctr = TarjanCounters {
        next_index: 0,
        num_components: 0,
        tarjan_sp: 0,
        members_len: 0,
    };

    for start in 0..n {
        if scratch.index[start] != UNVISITED {
            continue;
        }
        visit_root(
            scratch,
            n,
            start,
            has_edge,
            component_id,
            &mut spans_out,
            &mut ctr,
        );
    }
    ctr.num_components
}

#[verified_engine::verified]
fn visit_root<F>(
    scratch: &mut TarjanScratch<'_, '_>,
    n: usize,
    start: usize,
    has_edge: &mut F,
    component_id: &mut [usize],
    spans_out: &mut Option<(&mut [usize], &mut [[usize; 2]])>,
    ctr: &mut TarjanCounters,
) where
    F: FnMut(usize, usize) -> bool,
{
    debug_assert!(start < n);
    push_node(scratch, start, 0, ctr);
    let mut call_sp = 1usize;

    while call_sp > 0 {
        let top = call_sp - 1;
        let u = scratch.call_node[top];
        let v = scratch.call_next_edge[top];

        if v < n {
            scratch.call_next_edge[top] = v + 1;
            if !has_edge(u, v) {
                continue;
            }
            if scratch.index[v] == UNVISITED {
                push_node(scratch, v, call_sp, ctr);
                call_sp += 1;
            } else if scratch.on_stack.get(v) && scratch.index[v] < scratch.lowlink[u] {
                scratch.lowlink[u] = scratch.index[v];
            }
        } else {
            call_sp -= 1;
            finish_node(scratch, u, call_sp, component_id, spans_out, ctr);
        }
    }
}

#[inline]
fn push_node(
    scratch: &mut TarjanScratch<'_, '_>,
    node: usize,
    call_sp: usize,
    ctr: &mut TarjanCounters,
) {
    scratch.index[node] = ctr.next_index;
    scratch.lowlink[node] = ctr.next_index;
    ctr.next_index += 1;
    scratch.tarjan_stack[ctr.tarjan_sp] = node;
    ctr.tarjan_sp += 1;
    scratch.on_stack.set(node, true);
    scratch.call_node[call_sp] = node;
    scratch.call_next_edge[call_sp] = 0;
}

#[inline]
fn finish_node(
    scratch: &mut TarjanScratch<'_, '_>,
    u: usize,
    call_sp: usize,
    component_id: &mut [usize],
    spans_out: &mut Option<(&mut [usize], &mut [[usize; 2]])>,
    ctr: &mut TarjanCounters,
) {
    if call_sp > 0 {
        let parent = scratch.call_node[call_sp - 1];
        if scratch.lowlink[u] < scratch.lowlink[parent] {
            scratch.lowlink[parent] = scratch.lowlink[u];
        }
    }
    if scratch.lowlink[u] == scratch.index[u] {
        let cid = ctr.num_components;
        ctr.num_components += 1;
        let span_start = ctr.members_len;
        loop {
            ctr.tarjan_sp -= 1;
            let w = scratch.tarjan_stack[ctr.tarjan_sp];
            scratch.on_stack.set(w, false);
            component_id[w] = cid;
            if let Some((members, _)) = spans_out.as_mut() {
                members[ctr.members_len] = w;
                ctr.members_len += 1;
            }
            if w == u {
                break;
            }
        }
        if let Some((members, spans)) = spans_out.as_mut() {
            members[span_start..ctr.members_len].sort_unstable();
            spans[cid] = [span_start, ctr.members_len];
        }
    }
}

#[verified_engine::verified]
fn classify_sinks_slice<F>(
    n: usize,
    num_components: usize,
    component_id: &[usize],
    is_closed: &mut [bool],
    has_edge: &mut F,
) -> SccSummary
where
    F: FnMut(usize, usize) -> bool,
{
    debug_assert!(num_components >= 1 && num_components <= n);
    is_closed[..num_components].fill(true);

    for (u, &cu) in component_id.iter().enumerate().take(n) {
        if !is_closed[cu] {
            continue;
        }
        for (v, &cv) in component_id.iter().enumerate().take(n) {
            if cv != cu && has_edge(u, v) {
                is_closed[cu] = false;
                break;
            }
        }
    }

    let mut num_sink_components = 0usize;
    let mut unique_sink_cid = 0usize;
    for (cid, &closed) in is_closed.iter().enumerate().take(num_components) {
        if closed {
            num_sink_components += 1;
            unique_sink_cid = cid;
        }
    }
    let unique_sink_size = if num_sink_components == 1 {
        component_id[..n]
            .iter()
            .filter(|&&cid| cid == unique_sink_cid)
            .count()
    } else {
        0
    };

    SccSummary {
        num_components,
        num_sink_components,
        unique_sink_size,
    }
}

/// Computes per-row off-diagonal maximum positive magnitude for scale-invariant edge detection.
#[verified_engine::verified]
pub(super) fn compute_off_diagonal_scales(matrix: &[f64], n: usize, row_scales: &mut [f64]) {
    debug_assert!(matrix.len() >= n * n);
    debug_assert!(row_scales.len() >= n);
    for (i, row_scale) in row_scales.iter_mut().enumerate().take(n) {
        let row_offset = i * n;
        let mut max_pos = 0.0_f64;
        for j in 0..n {
            if i != j {
                let v = matrix[row_offset + j];
                if v > max_pos {
                    max_pos = v;
                }
            }
        }
        *row_scale = max_pos;
    }
}

#[inline]
fn has_directed_edge(matrix: &[f64], row_scales: &[f64], n: usize, u: usize, v: usize) -> bool {
    let scale = row_scales[u];
    u != v && scale > 0.0 && matrix[flatten_2d_index(v, u, n)] > scale * EDGE_REL_TOL
}

/// Runs iterative Tarjan SCC traversal on `matrix` ($n \times n$) using `ws` views and
/// identifies closed sink components.
#[verified_engine::verified]
pub(super) fn decompose_tarjan(
    ws: &mut StochasticViews<'_>,
    matrix: &[f64],
    n: usize,
) -> SccSummary {
    debug_assert!(n > 0 && matrix.len() >= n * n);
    compute_off_diagonal_scales(matrix, n, &mut ws.row_scales[..n]);
    let row_scales: &[f64] = &ws.row_scales[..n];
    let mut edge_pred = |u: usize, v: usize| has_directed_edge(matrix, row_scales, n, u, v);
    let mut scratch = TarjanScratch {
        index: &mut ws.tarjan_index[..n],
        lowlink: &mut ws.tarjan_lowlink[..n],
        on_stack: &mut ws.tarjan_on_stack,
        tarjan_stack: &mut ws.tarjan_stack[..n],
        call_node: &mut ws.call_node[..n],
        call_next_edge: &mut ws.call_next_edge[..n],
    };
    let num_components = run_tarjan_traversal(
        &mut scratch,
        n,
        &mut edge_pred,
        &mut ws.component_id[..n],
        None,
    );
    classify_closed_sinks(ws, matrix, n, num_components)
}

#[verified_engine::verified]
fn classify_closed_sinks(
    ws: &mut StochasticViews<'_>,
    matrix: &[f64],
    n: usize,
    num_components: usize,
) -> SccSummary {
    debug_assert!(num_components >= 1 && num_components <= n);
    ws.component_is_sink.fill(true);

    for u in 0..n {
        let cu = ws.component_id[u];
        if !ws.component_is_sink.get(cu) {
            continue;
        }
        for v in 0..n {
            if ws.component_id[v] != cu && has_directed_edge(matrix, &ws.row_scales[..n], n, u, v) {
                ws.component_is_sink.set(cu, false);
                break;
            }
        }
    }

    let mut num_sink_components = 0usize;
    let mut unique_sink_cid = 0usize;
    for cid in 0..num_components {
        if ws.component_is_sink.get(cid) {
            num_sink_components += 1;
            unique_sink_cid = cid;
        }
    }

    let mut unique_sink_size = 0usize;
    if num_sink_components == 1 {
        for (state, &cid) in ws.component_id[..n].iter().enumerate() {
            if cid == unique_sink_cid {
                ws.sink_members[unique_sink_size] = state;
                unique_sink_size += 1;
            }
        }
    }

    SccSummary {
        num_components,
        num_sink_components,
        unique_sink_size,
    }
}
