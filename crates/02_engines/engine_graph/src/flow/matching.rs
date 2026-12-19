// [cite:engine_graph]
//! Zero-allocation Hopcroft-Karp maximum-cardinality bipartite matching ($O(|E|\sqrt{|V|})$)
//! over [`CsrStructureView`].

use crate::csr::{NO_VERTEX, validate_output_len};
use crate::error::GraphError;
use math_memory::{ArenaLayout, SolverWorkspace};
use math_scalars::csr::CsrStructureView;

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for [`bipartite_matching_into`]
/// on a bipartite graph with `n_left` left vertices.
#[inline]
#[must_use]
pub fn bipartite_matching_workspace_bytes(n_left: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<usize>(n_left).is_ok()
        && layout.reserve::<usize>(n_left).is_ok()
        && layout.reserve::<usize>(n_left).is_ok()
        && layout.reserve::<usize>(n_left).is_ok()
        && layout.reserve::<usize>(n_left).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

fn hk_bfs(
    graph: CsrStructureView<'_>,
    n_left: usize,
    match_left: &[usize],
    match_right: &[usize],
    dist: &mut [usize],
    queue: &mut [usize],
) -> bool {
    let mut qh = 0usize;
    let mut qt = 0usize;
    for u in 0..n_left {
        if match_left[u] == NO_VERTEX {
            dist[u] = 0;
            queue[qt] = u;
            qt += 1;
        } else {
            dist[u] = NO_VERTEX;
        }
    }
    let mut found_free_right = false;
    while qh < qt {
        let u = queue[qh];
        qh += 1;
        let next_d = dist[u] + 1;
        for &v in graph.row_cols(u) {
            let mu = match_right[v];
            if mu == NO_VERTEX {
                found_free_right = true;
            } else if dist[mu] == NO_VERTEX {
                dist[mu] = next_d;
                queue[qt] = mu;
                qt += 1;
            }
        }
    }
    found_free_right
}

struct HkScratch<'a> {
    dist: &'a mut [usize],
    iter: &'a mut [usize],
    stack_u: &'a mut [usize],
    stack_v: &'a mut [usize],
}

fn hk_dfs_augment(
    graph: CsrStructureView<'_>,
    start_u: usize,
    match_left: &mut [usize],
    match_right: &mut [usize],
    sc: &mut HkScratch<'_>,
) -> bool {
    sc.stack_u[0] = start_u;
    sc.stack_v[0] = NO_VERTEX;
    let mut depth = 1usize;

    while depth > 0 {
        let top = depth - 1;
        let u = sc.stack_u[top];
        let cols = graph.row_cols(u);
        let mut advanced = false;

        while sc.iter[u] < cols.len() {
            let v = cols[sc.iter[u]];
            sc.iter[u] += 1;
            let mu = match_right[v];
            if mu == NO_VERTEX {
                sc.stack_v[top] = v;
                for k in 0..depth {
                    let uk = sc.stack_u[k];
                    let vk = sc.stack_v[k];
                    match_left[uk] = vk;
                    match_right[vk] = uk;
                }
                return true;
            }
            if sc.dist[mu] == sc.dist[u] + 1 {
                sc.stack_v[top] = v;
                sc.stack_u[depth] = mu;
                sc.stack_v[depth] = NO_VERTEX;
                depth += 1;
                advanced = true;
                break;
            }
        }
        if !advanced {
            sc.dist[u] = NO_VERTEX;
            depth -= 1;
        }
    }
    false
}

/// Computes a maximum-cardinality matching in a bipartite graph $G = (L \cup R, E)$ using
/// Hopcroft-Karp in $O(|E|\sqrt{|L| + |R|})$ time with zero heap allocations.
///
/// Rows of `bipartite` index left vertices $0 \dots |L|-1$ and columns index right vertices
/// $0 \dots |R|-1$. Unmatched vertices receive `NO_VERTEX`.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Strictly iterative BFS/DFS phases with current-arc pointers; deterministic tie-breaking by CSR row order.
///
/// # Domain of Validity
/// `match_left.len() >= bipartite.nrows()` and `match_right.len() >= bipartite.ncols()`.
#[verified_engine::verified]
pub fn bipartite_matching_into(
    bipartite: CsrStructureView<'_>,
    match_left: &mut [usize],
    match_right: &mut [usize],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<usize, GraphError> {
    let n_left = bipartite.nrows();
    let n_right = bipartite.ncols();
    validate_output_len(match_left.len(), n_left)?;
    validate_output_len(match_right.len(), n_right)?;

    match_left[..n_left].fill(NO_VERTEX);
    match_right[..n_right].fill(NO_VERTEX);
    if n_left == 0 || n_right == 0 {
        return Ok(0);
    }

    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let queue = cur.alloc_slice::<usize>(n_left)?;
    let mut sc = HkScratch {
        dist: cur.alloc_slice::<usize>(n_left)?,
        iter: cur.alloc_slice::<usize>(n_left)?,
        stack_u: cur.alloc_slice::<usize>(n_left)?,
        stack_v: cur.alloc_slice::<usize>(n_left)?,
    };

    let mut matched = 0usize;
    while hk_bfs(bipartite, n_left, match_left, match_right, sc.dist, queue) {
        sc.iter[..n_left].fill(0);
        for u in 0..n_left {
            if match_left[u] == NO_VERTEX
                && hk_dfs_augment(bipartite, u, match_left, match_right, &mut sc)
            {
                matched += 1;
            }
        }
    }
    Ok(matched)
}
