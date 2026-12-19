// [cite:engine_graph]
//! Zero-allocation Demoucron-Malgrange-Pertuiset (DMP) planarity test with iterative Tarjan
//! biconnected-component decomposition over [`CsrStructureView`].

use crate::csr::{NO_VERTEX, validate_square_structure};
use crate::error::GraphError;
use crate::structure::planarity_dmp::{DmpScratch, dmp_biconnected_is_planar, dmp_workspace_bytes};
use math_memory::{ArenaLayout, SolverWorkspace};
use math_scalars::csr::CsrStructureView;
use math_scalars::csr::csr_prefix_sum_and_cursors;

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`is_planar_into`]
/// on a graph with `num_nodes` vertices and `num_edges` CSR non-zeros.
#[inline]
#[must_use]
pub fn planarity_workspace_bytes(num_nodes: usize, num_edges: usize) -> usize {
    let max_simple = num_nodes.saturating_mul(3);
    let max_half = max_simple.saturating_mul(2);
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<usize>(num_nodes + 1).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_edges).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(max_simple).is_ok()
        && layout.reserve::<usize>(max_simple).is_ok()
        && layout.reserve::<usize>(num_nodes + 1).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(max_half).is_ok()
        && layout.reserve::<usize>(max_half).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(max_simple).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(max_simple).is_ok()
        && layout.reserve::<usize>(max_simple).is_ok();
    if !ok {
        return usize::MAX;
    }
    layout
        .total_bytes()
        .saturating_add(dmp_workspace_bytes(num_nodes, max_simple))
}

struct SimpleEdgeScratch<'a> {
    row_ptr: &'a mut [usize],
    cursor: &'a mut [usize],
    col_buf: &'a mut [usize],
    stamp: &'a mut [usize],
    eu: &'a mut [usize],
    ev: &'a mut [usize],
}

fn collect_simple_edges(
    graph: CsrStructureView<'_>,
    n: usize,
    sc: &mut SimpleEdgeScratch<'_>,
) -> Option<usize> {
    sc.row_ptr[..=n].fill(0);
    for u in 0..n {
        for &v in graph.row_cols(u) {
            if u != v {
                let a = u.min(v);
                sc.row_ptr[a + 1] += 1;
            }
        }
    }
    csr_prefix_sum_and_cursors(sc.row_ptr, sc.cursor);
    for u in 0..n {
        for &v in graph.row_cols(u) {
            if u != v {
                let (a, b) = if u < v { (u, v) } else { (v, u) };
                let pos = sc.cursor[a];
                sc.col_buf[pos] = b;
                sc.cursor[a] = pos + 1;
            }
        }
    }
    sc.stamp[..n].fill(NO_VERTEX);
    let max_planar_edges = 3 * n - 6;
    let mut e_count = 0usize;
    for a in 0..n {
        for &b in &sc.col_buf[sc.row_ptr[a]..sc.row_ptr[a + 1]] {
            if sc.stamp[b] != a {
                sc.stamp[b] = a;
                if e_count >= max_planar_edges {
                    return None;
                }
                sc.eu[e_count] = a;
                sc.ev[e_count] = b;
                e_count += 1;
            }
        }
    }
    Some(e_count)
}

struct UndirectedCsrBuf<'a> {
    adj_ptr: &'a mut [usize],
    adj_cur: &'a mut [usize],
    adj_col: &'a mut [usize],
    adj_eid: &'a mut [usize],
}

fn build_undirected_csr(
    n: usize,
    e_count: usize,
    eu: &[usize],
    ev: &[usize],
    out: &mut UndirectedCsrBuf<'_>,
) {
    out.adj_ptr[..=n].fill(0);
    for e in 0..e_count {
        out.adj_ptr[eu[e] + 1] += 1;
        out.adj_ptr[ev[e] + 1] += 1;
    }
    csr_prefix_sum_and_cursors(out.adj_ptr, out.adj_cur);
    for e in 0..e_count {
        let u = eu[e];
        let v = ev[e];
        let pu = out.adj_cur[u];
        out.adj_col[pu] = v;
        out.adj_eid[pu] = e;
        out.adj_cur[u] = pu + 1;

        let pv = out.adj_cur[v];
        out.adj_col[pv] = u;
        out.adj_eid[pv] = e;
        out.adj_cur[v] = pv + 1;
    }
}

struct BccRunner<'a> {
    eu: &'a [usize],
    ev: &'a [usize],
    adj_ptr: &'a [usize],
    adj_col: &'a [usize],
    adj_eid: &'a [usize],
    disc: &'a mut [usize],
    low: &'a mut [usize],
    parent_edge: &'a mut [usize],
    call_node: &'a mut [usize],
    call_idx: &'a mut [usize],
    edge_stack: &'a mut [usize],
    vmap: &'a mut [usize],
    bu: &'a mut [usize],
    bv: &'a mut [usize],
    timer: usize,
    edge_sp: usize,
}

impl BccRunner<'_> {
    fn test_popped_block(
        &mut self,
        stop_eid: usize,
        dmp: &mut DmpScratch<'_>,
    ) -> Result<bool, GraphError> {
        let mut mb = 0usize;
        let mut nb = 0usize;
        while self.edge_sp > 0 {
            self.edge_sp -= 1;
            let eid = self.edge_stack[self.edge_sp];
            let u = self.eu[eid];
            let v = self.ev[eid];
            let lu = if self.vmap[u] == NO_VERTEX {
                let id = nb;
                self.vmap[u] = id;
                nb += 1;
                id
            } else {
                self.vmap[u]
            };
            let lv = if self.vmap[v] == NO_VERTEX {
                let id = nb;
                self.vmap[v] = id;
                nb += 1;
                id
            } else {
                self.vmap[v]
            };
            self.bu[mb] = lu;
            self.bv[mb] = lv;
            mb += 1;
            if eid == stop_eid {
                break;
            }
        }
        let planar = if nb >= 5 && mb > nb {
            if mb > 3 * nb - 6 {
                false
            } else {
                dmp_biconnected_is_planar(nb, mb, &self.bu[..mb], &self.bv[..mb], dmp)?
            }
        } else {
            true
        };
        for &eid in &self.edge_stack[self.edge_sp..self.edge_sp + mb] {
            self.vmap[self.eu[eid]] = NO_VERTEX;
            self.vmap[self.ev[eid]] = NO_VERTEX;
        }
        Ok(planar)
    }

    fn dfs_component(
        &mut self,
        start: usize,
        dmp: &mut DmpScratch<'_>,
    ) -> Result<bool, GraphError> {
        self.disc[start] = self.timer;
        self.low[start] = self.timer;
        self.timer += 1;
        self.parent_edge[start] = NO_VERTEX;
        self.call_node[0] = start;
        self.call_idx[0] = self.adj_ptr[start];
        let mut depth = 1usize;

        while depth > 0 {
            let top = depth - 1;
            let u = self.call_node[top];
            let end = self.adj_ptr[u + 1];
            if self.call_idx[top] < end {
                let idx = self.call_idx[top];
                self.call_idx[top] = idx + 1;
                let v = self.adj_col[idx];
                let eid = self.adj_eid[idx];
                if eid == self.parent_edge[u] {
                    continue;
                }
                if self.disc[v] == NO_VERTEX {
                    self.edge_stack[self.edge_sp] = eid;
                    self.edge_sp += 1;
                    self.disc[v] = self.timer;
                    self.low[v] = self.timer;
                    self.timer += 1;
                    self.parent_edge[v] = eid;
                    self.call_node[depth] = v;
                    self.call_idx[depth] = self.adj_ptr[v];
                    depth += 1;
                } else if self.disc[v] < self.disc[u] {
                    self.edge_stack[self.edge_sp] = eid;
                    self.edge_sp += 1;
                    if self.disc[v] < self.low[u] {
                        self.low[u] = self.disc[v];
                    }
                }
            } else {
                depth -= 1;
                if depth > 0 {
                    let p = self.call_node[depth - 1];
                    if self.low[u] < self.low[p] {
                        self.low[p] = self.low[u];
                    }
                    if self.low[u] >= self.disc[p]
                        && !self.test_popped_block(self.parent_edge[u], dmp)?
                    {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }
}

/// Tests whether an undirected CSR graph is planar via iterative biconnected-component
/// decomposition and the Demoucron-Malgrange-Pertuiset (DMP) face-embedding algorithm with zero
/// heap allocations.
///
/// Self-loops and parallel edges are ignored (planarity depends only on the underlying simple graph).
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Exact topological planarity criterion: rejects $K_5$ and $K_{3,3}$ minors (including Petersen
/// graphs) and accepts all planar graphs (trees, outerplanar, grids, wheels, platonic solids).
///
/// # Domain of Validity
/// `graph` must be square (`nrows == ncols`).
#[verified_engine::verified]
pub fn is_planar_into(
    graph: CsrStructureView<'_>,
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<bool, GraphError> {
    let n = validate_square_structure(graph)?;
    if n <= 4 {
        return Ok(true);
    }

    let max_simple = 3 * n;
    let max_half = 2 * max_simple;
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let row_ptr = cur.alloc_slice::<usize>(n + 1)?;
    let cursor = cur.alloc_slice::<usize>(n)?;
    let col_buf = cur.alloc_slice::<usize>(graph.nnz())?;
    let stamp = cur.alloc_slice::<usize>(n)?;
    let eu = cur.alloc_slice::<usize>(max_simple)?;
    let ev = cur.alloc_slice::<usize>(max_simple)?;
    let mut simple_sc = SimpleEdgeScratch {
        row_ptr,
        cursor,
        col_buf,
        stamp,
        eu,
        ev,
    };

    let Some(e_count) = collect_simple_edges(graph, n, &mut simple_sc) else {
        return Ok(false);
    };

    let adj_ptr = cur.alloc_slice::<usize>(n + 1)?;
    let adj_cur = cur.alloc_slice::<usize>(n)?;
    let adj_col = cur.alloc_slice::<usize>(max_half)?;
    let adj_eid = cur.alloc_slice::<usize>(max_half)?;
    let mut csr_buf = UndirectedCsrBuf {
        adj_ptr,
        adj_cur,
        adj_col,
        adj_eid,
    };
    build_undirected_csr(n, e_count, simple_sc.eu, simple_sc.ev, &mut csr_buf);
    let eu = simple_sc.eu;
    let ev = simple_sc.ev;
    let adj_ptr = csr_buf.adj_ptr;
    let adj_col = csr_buf.adj_col;
    let adj_eid = csr_buf.adj_eid;

    let disc = cur.alloc_slice::<usize>(n)?;
    let low = cur.alloc_slice::<usize>(n)?;
    let parent_edge = cur.alloc_slice::<usize>(n)?;
    let call_node = cur.alloc_slice::<usize>(n)?;
    let call_idx = cur.alloc_slice::<usize>(n)?;
    let edge_stack = cur.alloc_slice::<usize>(max_simple)?;
    let vmap = cur.alloc_slice::<usize>(n)?;
    let bu = cur.alloc_slice::<usize>(max_simple)?;
    let bv = cur.alloc_slice::<usize>(max_simple)?;
    let mut dmp = DmpScratch::carve(&mut cur, n, max_simple)?;

    disc.fill(NO_VERTEX);
    vmap.fill(NO_VERTEX);
    let mut runner = BccRunner {
        eu,
        ev,
        adj_ptr,
        adj_col,
        adj_eid,
        disc,
        low,
        parent_edge,
        call_node,
        call_idx,
        edge_stack,
        vmap,
        bu,
        bv,
        timer: 0,
        edge_sp: 0,
    };
    for v in 0..n {
        if runner.disc[v] == NO_VERTEX && !runner.dfs_component(v, &mut dmp)? {
            return Ok(false);
        }
    }
    Ok(true)
}
