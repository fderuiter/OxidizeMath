// [cite:engine_graph]
//! Linear $O(|V| + |E|)$ iterative sparse Tarjan Strongly Connected Components (SCC) and
//! deduplicated Condensation DAG construction over [`CsrStructureView`].

use crate::csr::{NO_VERTEX, validate_output_len, validate_square_structure};
use crate::error::GraphError;
use math_memory::{ArenaLayout, FlagSlice, SolverWorkspace};
use math_scalars::csr::CsrStructureView;
use math_scalars::csr::csr_prefix_sum_and_cursors;

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`sparse_tarjan_scc_into`]
/// on `num_nodes` vertices.
#[inline]
#[must_use]
pub fn sparse_tarjan_scc_workspace_bytes(num_nodes: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve_flags(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`condensation_dag_into`]
/// on `num_nodes` vertices and `num_components` SCCs.
#[inline]
#[must_use]
pub fn condensation_dag_workspace_bytes(num_nodes: usize, num_components: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<usize>(num_components + 1).is_ok()
        && layout.reserve::<usize>(num_components).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_components).is_ok()
        && layout.reserve::<usize>(num_components).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

struct SparseTarjanState<'a, 'b> {
    disc: &'a mut [usize],
    low: &'a mut [usize],
    on_stack: &'a mut FlagSlice<'b>,
    tarjan_stack: &'a mut [usize],
    call_node: &'a mut [usize],
    call_edge: &'a mut [usize],
    timer: usize,
    tarjan_sp: usize,
    num_comp: usize,
}

impl SparseTarjanState<'_, '_> {
    fn dfs_from(&mut self, graph: CsrStructureView<'_>, start: usize, component_id: &mut [usize]) {
        self.disc[start] = self.timer;
        self.low[start] = self.timer;
        self.timer += 1;
        self.tarjan_stack[self.tarjan_sp] = start;
        self.tarjan_sp += 1;
        self.on_stack.set(start, true);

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
                if self.disc[v] == NO_VERTEX {
                    self.disc[v] = self.timer;
                    self.low[v] = self.timer;
                    self.timer += 1;
                    self.tarjan_stack[self.tarjan_sp] = v;
                    self.tarjan_sp += 1;
                    self.on_stack.set(v, true);
                    self.call_node[depth] = v;
                    self.call_edge[depth] = 0;
                    depth += 1;
                } else if self.on_stack.get(v) && self.disc[v] < self.low[u] {
                    self.low[u] = self.disc[v];
                }
            } else {
                if self.low[u] == self.disc[u] {
                    let cid = self.num_comp;
                    self.num_comp += 1;
                    loop {
                        self.tarjan_sp -= 1;
                        let w = self.tarjan_stack[self.tarjan_sp];
                        self.on_stack.set(w, false);
                        component_id[w] = cid;
                        if w == u {
                            break;
                        }
                    }
                }
                depth -= 1;
                if depth > 0 {
                    let p = self.call_node[depth - 1];
                    if self.low[u] < self.low[p] {
                        self.low[p] = self.low[u];
                    }
                }
            }
        }
    }
}

/// Computes Strongly Connected Components (SCCs) of a sparse directed graph via iterative Tarjan
/// DFS in linear $O(|V| + |E|)$ time with zero heap allocations.
///
/// Writes component IDs `0..num_components` into `component_id[..n]` in reverse topological order
/// (sinks receive lower IDs) and returns `num_components`.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Strictly iterative (no call-stack recursion); scales linearly with sparse CSR adjacency lists.
///
/// # Domain of Validity
/// `graph` must be square and `component_id.len() >= nrows`.
#[verified_engine::verified]
pub fn sparse_tarjan_scc_into(
    graph: CsrStructureView<'_>,
    component_id: &mut [usize],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, GraphError> {
    let n = validate_square_structure(graph)?;
    validate_output_len(component_id.len(), n)?;
    if n == 0 {
        return Ok(0);
    }

    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let disc = cur.alloc_slice::<usize>(n)?;
    let low = cur.alloc_slice::<usize>(n)?;
    let mut on_stack = cur.alloc_flags(n)?;
    let tarjan_stack = cur.alloc_slice::<usize>(n)?;
    let call_node = cur.alloc_slice::<usize>(n)?;
    let call_edge = cur.alloc_slice::<usize>(n)?;
    disc.fill(NO_VERTEX);

    let mut state = SparseTarjanState {
        disc,
        low,
        on_stack: &mut on_stack,
        tarjan_stack,
        call_node,
        call_edge,
        timer: 0,
        tarjan_sp: 0,
        num_comp: 0,
    };
    for v in 0..n {
        if state.disc[v] == NO_VERTEX {
            state.dfs_from(graph, v, component_id);
        }
    }
    Ok(state.num_comp)
}

/// Builds the deduplicated Condensation DAG CSR `(dag_row_ptr, dag_col_ind)` from a graph and its
/// SCC `component_id` assignment in $O(|V| + |E|)$ time with zero heap allocations.
///
/// Returns the number of unique directed inter-component edges written to `dag_col_ind[..num_dag_edges]`.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Groups vertices by SCC via counting sort and deduplicates outgoing component edges using a
/// timestamp marker array in `ws`, avoiding quadratic scans.
///
/// # Domain of Validity
/// `graph` must be square, `component_id.len() >= nrows` with all IDs `< num_components`,
/// `dag_row_ptr.len() >= num_components + 1`, and `dag_col_ind.len() >= graph.nnz()`.
#[verified_engine::verified]
pub fn condensation_dag_into(
    graph: CsrStructureView<'_>,
    component_id: &[usize],
    num_components: usize,
    dag_row_ptr: &mut [usize],
    dag_col_ind: &mut [usize],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, GraphError> {
    let n = validate_square_structure(graph)?;
    validate_output_len(component_id.len(), n)?;
    validate_output_len(dag_row_ptr.len(), num_components + 1)?;
    for &cid in &component_id[..n] {
        if cid >= num_components {
            return Err(GraphError::InvalidVertex {
                vertex: cid,
                num_nodes: num_components,
            });
        }
    }
    if num_components == 0 {
        dag_row_ptr[0] = 0;
        return Ok(0);
    }

    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let comp_ptr = cur.alloc_slice::<usize>(num_components + 1)?;
    let comp_cursor = cur.alloc_slice::<usize>(num_components)?;
    let comp_nodes = cur.alloc_slice::<usize>(n)?;
    let seen_stamp = cur.alloc_slice::<usize>(num_components)?;
    let _scratch = cur.alloc_slice::<usize>(num_components)?;

    for &cid in &component_id[..n] {
        comp_ptr[cid + 1] += 1;
    }
    csr_prefix_sum_and_cursors(comp_ptr, comp_cursor);
    for (u, &cid) in component_id[..n].iter().enumerate() {
        let pos = comp_cursor[cid];
        comp_nodes[pos] = u;
        comp_cursor[cid] = pos + 1;
    }

    seen_stamp.fill(NO_VERTEX);
    dag_row_ptr[0] = 0;
    let mut edge_count = 0usize;
    for c in 0..num_components {
        seen_stamp[c] = c;
        for &u in &comp_nodes[comp_ptr[c]..comp_ptr[c + 1]] {
            for &v in graph.row_cols(u) {
                let cv = component_id[v];
                if seen_stamp[cv] != c {
                    seen_stamp[cv] = c;
                    if edge_count >= dag_col_ind.len() {
                        return Err(GraphError::InsufficientOutput {
                            required: edge_count + 1,
                            available: dag_col_ind.len(),
                        });
                    }
                    dag_col_ind[edge_count] = cv;
                    edge_count += 1;
                }
            }
        }
        dag_row_ptr[c + 1] = edge_count;
    }
    Ok(edge_count)
}
