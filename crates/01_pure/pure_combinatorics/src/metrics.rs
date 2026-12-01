// [cite:pure_combinatorics]
//! Zero-allocation `#![no_std]` BFS distances and network centrality/clustering metrics over [`CsrGraph`].

use crate::csr::CsrGraph;
use crate::error::{CombResult, CombinatoricsError};

/// Computes unweighted shortest-path hop distances from `source` into `dist_out` (`usize::MAX` if unreachable).
///
/// Returns the number of reachable vertices (including `source`).
pub fn bfs_distances_into(
    graph: &CsrGraph<'_>,
    source: usize,
    dist_out: &mut [usize],
    queue_scratch: &mut [usize],
) -> CombResult<usize> {
    let n = graph.num_vertices();
    if source >= n {
        return Err(CombinatoricsError::IndexOutOfBounds {
            index: source,
            len: n,
        });
    }
    if dist_out.len() < n || queue_scratch.len() < n {
        return Err(CombinatoricsError::ScratchCapacityExceeded {
            required: n,
            available: dist_out.len().min(queue_scratch.len()),
        });
    }
    dist_out[..n].fill(usize::MAX);
    dist_out[source] = 0;
    queue_scratch[0] = source;
    let mut head = 0usize;
    let mut tail = 1usize;
    let row_ptr = graph.row_ptr();
    let col_ind = graph.col_ind();
    while head < tail {
        let u = queue_scratch[head];
        head += 1;
        let next_d = dist_out[u] + 1;
        for &v in &col_ind[row_ptr[u]..row_ptr[u + 1]] {
            if dist_out[v] == usize::MAX {
                dist_out[v] = next_d;
                queue_scratch[tail] = v;
                tail += 1;
            }
        }
    }
    Ok(tail)
}

/// Computes normalized degree centrality $C_D(v) = \frac{\deg(v)}{n - 1}$ into `out`.
pub fn degree_centrality_into(graph: &CsrGraph<'_>, out: &mut [f64]) -> CombResult<()> {
    let n = graph.num_vertices();
    if out.len() < n {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: n,
            actual: out.len(),
        });
    }
    if n <= 1 {
        out[..n].fill(0.0);
        return Ok(());
    }
    let denom = (n - 1) as f64;
    let row_ptr = graph.row_ptr();
    for (v, slot) in out.iter_mut().take(n).enumerate() {
        let deg = row_ptr[v + 1] - row_ptr[v];
        *slot = (deg as f64) / denom;
    }
    Ok(())
}

/// Computes closeness centrality $C_C(v) = \frac{r_v - 1}{\sum_{u \ne v,\, d(v,u) < \infty} d(v, u)}$
/// into `out`, where $r_v$ is the count of vertices reachable from $v$.
///
/// Matches `(n - 1) / sum_d` on connected graphs and gracefully handles isolated vertices (`0.0`).
pub fn closeness_centrality_into(
    graph: &CsrGraph<'_>,
    out: &mut [f64],
    dist_scratch: &mut [usize],
    queue_scratch: &mut [usize],
) -> CombResult<()> {
    let n = graph.num_vertices();
    if out.len() < n {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: n,
            actual: out.len(),
        });
    }
    if n <= 1 {
        out[..n].fill(0.0);
        return Ok(());
    }
    for (v, slot) in out.iter_mut().enumerate().take(n) {
        let reached = bfs_distances_into(graph, v, dist_scratch, queue_scratch)?;
        let total_dist: usize = dist_scratch[..n]
            .iter()
            .copied()
            .filter(|&d| d != usize::MAX && d > 0)
            .sum();
        *slot = if total_dist > 0 && reached > 1 {
            ((reached - 1) as f64) / (total_dist as f64)
        } else {
            0.0
        };
    }
    Ok(())
}

/// Computes exact unweighted graph diameter $\max_{u,v} d(u, v)$, returning `None` if disconnected.
pub fn diameter_csr(
    graph: &CsrGraph<'_>,
    dist_scratch: &mut [usize],
    queue_scratch: &mut [usize],
) -> CombResult<Option<usize>> {
    let n = graph.num_vertices();
    if n <= 1 {
        return Ok(Some(0));
    }
    let mut max_d = 0usize;
    for v in 0..n {
        let reached = bfs_distances_into(graph, v, dist_scratch, queue_scratch)?;
        if reached < n {
            return Ok(None);
        }
        for &d in &dist_scratch[..n] {
            if d > max_d {
                max_d = d;
            }
        }
    }
    Ok(Some(max_d))
}

fn sorted_intersection_count(a: &[usize], b: &[usize], skip1: usize, skip2: usize) -> usize {
    let (mut i, mut j, mut count) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (va, vb) = (a[i], b[j]);
        if va == vb {
            if va != skip1 && va != skip2 {
                count += 1;
            }
            i += 1;
            j += 1;
        } else if va < vb {
            i += 1;
        } else {
            j += 1;
        }
    }
    count
}

fn is_sorted_strictly(slice: &[usize]) -> bool {
    slice.windows(2).all(|w| w[0] < w[1])
}

/// Computes local clustering coefficients $C(v) = \frac{2 |\{e_{uw} : u,w \in N(v)\}|}{k_v (k_v - 1)}$ into `out`.
pub fn clustering_coefficients_into(graph: &CsrGraph<'_>, out: &mut [f64]) -> CombResult<()> {
    let n = graph.num_vertices();
    if out.len() < n {
        return Err(CombinatoricsError::DimensionMismatch {
            expected: n,
            actual: out.len(),
        });
    }
    let row_ptr = graph.row_ptr();
    let col_ind = graph.col_ind();
    let all_sorted = (0..n).all(|u| is_sorted_strictly(&col_ind[row_ptr[u]..row_ptr[u + 1]]));
    for (v, slot) in out.iter_mut().take(n).enumerate() {
        let nbrs = &col_ind[row_ptr[v]..row_ptr[v + 1]];
        let deg = nbrs.len();
        if deg < 2 {
            *slot = 0.0;
            continue;
        }
        let mut closed_pairs = 0usize;
        if all_sorted {
            for &u in nbrs {
                if u != v {
                    let u_nbrs = &col_ind[row_ptr[u]..row_ptr[u + 1]];
                    closed_pairs += sorted_intersection_count(nbrs, u_nbrs, v, u);
                }
            }
            *slot = (closed_pairs as f64) / ((deg * (deg - 1)) as f64);
        } else {
            for i in 0..deg {
                for j in (i + 1)..deg {
                    let (u, w) = (nbrs[i], nbrs[j]);
                    if u != v && w != v && col_ind[row_ptr[u]..row_ptr[u + 1]].contains(&w) {
                        closed_pairs += 1;
                    }
                }
            }
            *slot = (2 * closed_pairs) as f64 / ((deg * (deg - 1)) as f64);
        }
    }
    Ok(())
}

/// Computes the average clustering coefficient $\bar{C} = \frac{1}{n} \sum_{v=0}^{n-1} C(v)$.
pub fn average_clustering_csr(graph: &CsrGraph<'_>, scratch: &mut [f64]) -> CombResult<f64> {
    let n = graph.num_vertices();
    if n == 0 {
        return Ok(0.0);
    }
    clustering_coefficients_into(graph, scratch)?;
    let sum: f64 = scratch[..n].iter().copied().sum();
    Ok(sum / (n as f64))
}
