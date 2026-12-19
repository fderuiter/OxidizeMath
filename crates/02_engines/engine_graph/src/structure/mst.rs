// [cite:engine_graph]
//! Zero-allocation Kruskal Minimum Spanning Tree / Forest using Disjoint-Set Union (DSU) and
//! in-place heapsort over caller `SolverWorkspace` memory.

use crate::csr::{validate_output_len, validate_square_weighted};
use crate::error::GraphError;
use crate::shortest_path::validate_finite_weights;
use math_memory::{ArenaLayout, SolverWorkspace};
use math_scalars::csr::CsrView;

/// Summary returned by [`kruskal_mst_into`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MstResult {
    /// Number of edges written to `mst_edges[..num_edges]`.
    pub num_edges: usize,
    /// Sum of weights of all selected spanning forest edges.
    pub total_weight: f64,
    /// Number of connected components (`1` iff the graph is connected).
    pub num_components: usize,
}

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`kruskal_mst_into`]
/// on a graph with `num_nodes` vertices and `num_edges` CSR non-zeros.
#[inline]
#[must_use]
pub fn kruskal_workspace_bytes(num_nodes: usize, num_edges: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<u8>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_edges).is_ok()
        && layout.reserve::<usize>(num_edges).is_ok()
        && layout.reserve::<f64>(num_edges).is_ok()
        && layout.reserve::<usize>(num_edges).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        let p = parent[x];
        parent[x] = parent[p];
        x = p;
    }
    x
}

fn dsu_union(parent: &mut [usize], rank: &mut [u8], a: usize, b: usize) -> bool {
    let ra = dsu_find(parent, a);
    let rb = dsu_find(parent, b);
    if ra == rb {
        return false;
    }
    if rank[ra] < rank[rb] {
        parent[ra] = rb;
    } else if rank[ra] > rank[rb] {
        parent[rb] = ra;
    } else {
        parent[rb] = ra;
        rank[ra] = rank[ra].saturating_add(1);
    }
    true
}

fn edge_gt(i: usize, j: usize, eu: &[usize], ev: &[usize], ew: &[f64]) -> bool {
    ew[i] > ew[j] || (ew[i] == ew[j] && (eu[i], ev[i]) > (eu[j], ev[j]))
}

fn sift_down_edges(
    order: &mut [usize],
    mut root: usize,
    end: usize,
    eu: &[usize],
    ev: &[usize],
    ew: &[f64],
) {
    loop {
        let left = (root << 1) + 1;
        if left >= end {
            break;
        }
        let right = left + 1;
        let mut largest = left;
        if right < end && edge_gt(order[right], order[left], eu, ev, ew) {
            largest = right;
        }
        if edge_gt(order[largest], order[root], eu, ev, ew) {
            order.swap(root, largest);
            root = largest;
        } else {
            break;
        }
    }
}

fn heapsort_edges(order: &mut [usize], eu: &[usize], ev: &[usize], ew: &[f64]) {
    let len = order.len();
    if len <= 1 {
        return;
    }
    let mut start = len / 2;
    while start > 0 {
        start -= 1;
        sift_down_edges(order, start, len, eu, ev, ew);
    }
    let mut end = len;
    while end > 1 {
        end -= 1;
        order.swap(0, end);
        sift_down_edges(order, 0, end, eu, ev, ew);
    }
}

/// Computes a Minimum Spanning Tree (or Minimum Spanning Forest on disconnected graphs) via
/// Kruskal's algorithm with path-halving Disjoint-Set Union in $O(|E|\log|E|)$ time and zero heap allocations.
///
/// Treats each CSR entry `(u, v, w)` as an undirected edge; self-loops (`u == v`) are ignored.
/// Selected edges `(u, v, w)` are written to `mst_edges[..result.num_edges]`.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Deterministic tie-breaking by `(weight, u, v)` using in-place heapsort over caller workspace memory.
///
/// # Domain of Validity
/// `graph` must be square with finite weights, and `mst_edges.len() >= nrows.saturating_sub(1)`.
#[verified_engine::verified]
pub fn kruskal_mst_into(
    graph: CsrView<'_, f64>,
    mst_edges: &mut [(usize, usize, f64)],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<MstResult, GraphError> {
    let n = validate_square_weighted(graph)?;
    validate_output_len(mst_edges.len(), n.saturating_sub(1))?;
    validate_finite_weights(graph.values())?;
    if n == 0 {
        return Ok(MstResult {
            num_edges: 0,
            total_weight: 0.0,
            num_components: 0,
        });
    }

    let m = graph.nnz();
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let parent = cur.alloc_slice::<usize>(n)?;
    let rank = cur.alloc_slice::<u8>(n)?;
    let eu = cur.alloc_slice::<usize>(m)?;
    let ev = cur.alloc_slice::<usize>(m)?;
    let ew = cur.alloc_slice::<f64>(m)?;
    let order = cur.alloc_slice::<usize>(m)?;

    for (i, p) in parent.iter_mut().enumerate() {
        *p = i;
    }
    let mut count = 0usize;
    for u in 0..n {
        let (cols, vals) = graph.row_entries(u);
        for (&v, &w) in cols.iter().zip(vals.iter()) {
            if u != v {
                let (a, b) = if u < v { (u, v) } else { (v, u) };
                eu[count] = a;
                ev[count] = b;
                ew[count] = w;
                order[count] = count;
                count += 1;
            }
        }
    }
    heapsort_edges(&mut order[..count], eu, ev, ew);

    let mut num_edges = 0usize;
    let mut total_weight = 0.0_f64;
    let mut components = n;
    for &idx in &order[..count] {
        if dsu_union(parent, rank, eu[idx], ev[idx]) {
            mst_edges[num_edges] = (eu[idx], ev[idx], ew[idx]);
            num_edges += 1;
            total_weight += ew[idx];
            components -= 1;
            if components == 1 {
                break;
            }
        }
    }
    Ok(MstResult {
        num_edges,
        total_weight,
        num_components: components,
    })
}
