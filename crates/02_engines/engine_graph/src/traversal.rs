// [cite:engine_graph]
//! Zero-allocation `#![no_std]` iterative Breadth-First Search (BFS) and Depth-First Search (DFS)
//! over [`CsrStructureView`] graphs.

use crate::csr::{NO_VERTEX, validate_output_len, validate_square_structure, validate_vertex};
use crate::error::GraphError;
use math_memory::{ArenaLayout, SolverWorkspace};
use math_scalars::csr::CsrStructureView;

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`bfs_into`] on `num_nodes` vertices.
#[inline]
#[must_use]
pub fn bfs_workspace_bytes(num_nodes: usize) -> usize {
    let mut layout = ArenaLayout::new();
    if layout.reserve::<usize>(num_nodes).is_ok() {
        layout.total_bytes()
    } else {
        usize::MAX
    }
}

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`dfs_into`] on `num_nodes` vertices.
#[inline]
#[must_use]
pub fn dfs_workspace_bytes(num_nodes: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<usize>(num_nodes).is_ok() && layout.reserve_flags(num_nodes).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

/// Runs iterative unweighted Breadth-First Search from `source` on a square [`CsrStructureView`].
///
/// Computes shortest-hop distances $d(s, v) = \min \{ k : \exists\text{ path } s \to^k v \}$
/// (`NO_VERTEX` if unreachable), BFS tree parents (`NO_VERTEX` for `source` and unreachable vertices),
/// and visitation order `order[0..visited]`, returning the number of visited vertices.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Exact integer arithmetic in $O(|V| + |E|)$ time with zero heap allocations.
///
/// # Domain of Validity
/// `graph` must be square (`nrows == ncols`), `source < nrows`, and `dist`, `parent`, `order`
/// must each have length at least `nrows`.
#[verified_engine::verified]
pub fn bfs_into(
    graph: CsrStructureView<'_>,
    source: usize,
    dist: &mut [usize],
    parent: &mut [usize],
    order: &mut [usize],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, GraphError> {
    let n = validate_square_structure(graph)?;
    validate_vertex(source, n)?;
    validate_output_len(dist.len(), n)?;
    validate_output_len(parent.len(), n)?;
    validate_output_len(order.len(), n)?;

    dist[..n].fill(NO_VERTEX);
    parent[..n].fill(NO_VERTEX);

    let mut sub = ws.reborrow();
    let queue = sub.alloc_slice::<usize>(n)?;
    dist[source] = 0;
    queue[0] = source;
    let mut head = 0usize;
    let mut tail = 1usize;

    while head < tail {
        let u = queue[head];
        order[head] = u;
        head += 1;
        let next_d = dist[u] + 1;
        for &v in graph.row_cols(u) {
            if dist[v] == NO_VERTEX {
                dist[v] = next_d;
                parent[v] = u;
                queue[tail] = v;
                tail += 1;
            }
        }
    }
    Ok(tail)
}

/// Runs iterative preorder Depth-First Search from `source` on a square [`CsrStructureView`].
///
/// Writes preorder visitation sequence `order[0..visited]` and DFS tree parents (`NO_VERTEX` for
/// `source` and unreachable vertices), returning the number of visited vertices.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Strictly iterative stack-free-recursion traversal in $O(|V| + |E|)$ time with zero heap allocations.
///
/// # Domain of Validity
/// `graph` must be square (`nrows == ncols`), `source < nrows`, and `order`, `parent` must each
/// have length at least `nrows`.
#[verified_engine::verified]
pub fn dfs_into(
    graph: CsrStructureView<'_>,
    source: usize,
    order: &mut [usize],
    parent: &mut [usize],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, GraphError> {
    let n = validate_square_structure(graph)?;
    validate_vertex(source, n)?;
    validate_output_len(order.len(), n)?;
    validate_output_len(parent.len(), n)?;

    parent[..n].fill(NO_VERTEX);
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let stack = cur.alloc_slice::<usize>(n)?;
    let mut visited = cur.alloc_flags(n)?;

    visited.set(source, true);
    stack[0] = source;
    let mut sp = 1usize;
    let mut count = 0usize;

    while sp > 0 {
        sp -= 1;
        let u = stack[sp];
        order[count] = u;
        count += 1;
        let neighbors = graph.row_cols(u);
        let mut idx = neighbors.len();
        while idx > 0 {
            idx -= 1;
            let v = neighbors[idx];
            if !visited.get(v) {
                visited.set(v, true);
                parent[v] = u;
                stack[sp] = v;
                sp += 1;
            }
        }
    }
    Ok(count)
}
