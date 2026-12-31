// [cite:engine_graph]
//! Zero-allocation Brandes (2001) unweighted $O(|V||E|)$ and weighted $O(|V||E| + |V|^2 \log |V|)$
//! betweenness centrality over CSR graphs.

use crate::csr::{
    NO_VERTEX, validate_output_len, validate_square_structure, validate_square_weighted,
};
use crate::error::GraphError;
use crate::heap::IndexedMinHeap;
use crate::shortest_path::validate_non_negative_weights;
use math_memory::{ArenaLayout, FlagSlice, SolverWorkspace};
use math_scalars::csr::{CsrStructureView, CsrView};

const WEIGHT_TIE_TOL: f64 = 1e-12;

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for
/// [`brandes_betweenness_unweighted_into`] on `num_nodes` vertices and `num_edges` CSR non-zeros.
#[inline]
#[must_use]
pub fn brandes_unweighted_workspace_bytes(num_nodes: usize, num_edges: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_edges).is_ok()
        && layout.reserve::<usize>(num_edges).is_ok()
        && layout.reserve::<f64>(num_nodes).is_ok()
        && layout.reserve::<f64>(num_nodes).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

/// Minimum aligned byte capacity required in a [`SolverWorkspace`] for
/// [`brandes_betweenness_weighted_into`] on `num_nodes` vertices and `num_edges` CSR non-zeros.
#[inline]
#[must_use]
pub fn brandes_weighted_workspace_bytes(num_nodes: usize, num_edges: usize) -> usize {
    let mut layout = ArenaLayout::new();
    let ok = layout.reserve::<f64>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_edges).is_ok()
        && layout.reserve::<usize>(num_edges).is_ok()
        && layout.reserve::<f64>(num_nodes).is_ok()
        && layout.reserve::<f64>(num_nodes).is_ok()
        && layout.reserve::<f64>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve::<usize>(num_nodes).is_ok()
        && layout.reserve_flags(num_nodes).is_ok();
    if ok { layout.total_bytes() } else { usize::MAX }
}

struct PredPool<'a> {
    head: &'a [usize],
    node: &'a [usize],
    next: &'a [usize],
}

struct WeightedBrandesScratch<'a> {
    dist: &'a mut [f64],
    stack: &'a mut [usize],
    pred_head: &'a mut [usize],
    pred_node: &'a mut [usize],
    pred_next: &'a mut [usize],
    sigma: &'a mut [f64],
    settled: FlagSlice<'a>,
    heap: IndexedMinHeap<'a>,
}

#[verified_engine::verified]
fn dijkstra_weighted_source(
    graph: CsrView<'_, f64>,
    s: usize,
    st: &mut WeightedBrandesScratch<'_>,
) -> Result<usize, GraphError> {
    st.dist.fill(f64::INFINITY);
    st.pred_head.fill(NO_VERTEX);
    st.sigma.fill(0.0);
    st.settled.clear();
    st.heap.clear();
    st.dist[s] = 0.0;
    st.sigma[s] = 1.0;
    st.heap.push_or_decrease(s, 0.0);
    let mut sp = 0usize;
    let mut pred_len = 0usize;

    while let Some((v, dv)) = st.heap.pop_min() {
        if st.settled.get(v) {
            continue;
        }
        st.settled.set(v, true);
        st.stack[sp] = v;
        sp += 1;
        let (cols, vals) = graph.row_entries(v);
        for (&w, &weight) in cols.iter().zip(vals.iter()) {
            if w == v || st.settled.get(w) {
                continue;
            }
            let cand = dv + weight;
            if !cand.is_finite() {
                return Err(GraphError::NumericalInstability {
                    reason: "weighted Brandes path distance overflowed finite f64 range",
                });
            }
            let dw = st.dist[w];
            let tol = if dw.is_infinite() {
                0.0
            } else {
                WEIGHT_TIE_TOL * cand.max(dw)
            };
            if dw.is_infinite() || dw - cand > tol {
                st.dist[w] = cand;
                st.sigma[w] = st.sigma[v];
                st.pred_node[pred_len] = v;
                st.pred_next[pred_len] = NO_VERTEX;
                st.pred_head[w] = pred_len;
                pred_len += 1;
                st.heap.push_or_decrease(w, cand);
            } else if (cand - dw).abs() <= tol {
                st.sigma[w] += st.sigma[v];
                st.pred_node[pred_len] = v;
                st.pred_next[pred_len] = st.pred_head[w];
                st.pred_head[w] = pred_len;
                pred_len += 1;
            }
        }
    }
    Ok(sp)
}

fn accumulate_dependencies(
    s: usize,
    stack: &[usize],
    preds: &PredPool<'_>,
    sigma: &[f64],
    delta: &mut [f64],
    out: &mut [f64],
) {
    delta.fill(0.0);
    let mut sp = stack.len();
    while sp > 0 {
        sp -= 1;
        let w = stack[sp];
        let coeff = (1.0 + delta[w]) / sigma[w];
        let mut p = preds.head[w];
        while p != NO_VERTEX {
            let v = preds.node[p];
            delta[v] += sigma[v] * coeff;
            p = preds.next[p];
        }
        if w != s {
            out[w] += delta[w];
        }
    }
}

fn scale_betweenness(out: &mut [f64], n: usize, undirected: bool, normalized: bool) {
    let mut scale = 1.0_f64;
    if undirected {
        scale *= 0.5;
    }
    if normalized {
        if n > 2 {
            let denom = if undirected {
                ((n - 1) * (n - 2)) as f64 * 0.5
            } else {
                ((n - 1) * (n - 2)) as f64
            };
            scale /= denom;
        } else {
            scale = 0.0;
        }
    }
    if (scale - 1.0).abs() > 0.0 {
        for val in &mut out[..n] {
            *val *= scale;
        }
    }
}

/// Computes exact unweighted betweenness centrality
/// $$C_B(v) = \sum_{s \neq v \neq t} \frac{\sigma_{st}(v)}{\sigma_{st}}$$
/// via Brandes (2001) in $O(|V||E|)$ time and $O(|V| + |E|)$ workspace with zero heap allocations.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Linked predecessor pool in caller `ws` avoids dynamic allocation; optional `undirected` halves
/// double-counted pairs and `normalized` divides by $(|V|-1)(|V|-2)$ (directed) or
/// $(|V|-1)(|V|-2)/2$ (undirected).
///
/// # Domain of Validity
/// `graph` must be square and `out.len() >= nrows`.
#[verified_engine::verified]
pub fn brandes_betweenness_unweighted_into(
    graph: CsrStructureView<'_>,
    undirected: bool,
    normalized: bool,
    out: &mut [f64],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), GraphError> {
    let n = validate_square_structure(graph)?;
    validate_output_len(out.len(), n)?;
    out[..n].fill(0.0);
    if n <= 2 {
        return Ok(());
    }

    let m = graph.nnz();
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let dist = cur.alloc_slice::<usize>(n)?;
    let queue = cur.alloc_slice::<usize>(n)?;
    let stack = cur.alloc_slice::<usize>(n)?;
    let pred_head = cur.alloc_slice::<usize>(n)?;
    let pred_node = cur.alloc_slice::<usize>(m)?;
    let pred_next = cur.alloc_slice::<usize>(m)?;
    let sigma = cur.alloc_slice::<f64>(n)?;
    let delta = cur.alloc_slice::<f64>(n)?;

    for s in 0..n {
        dist.fill(NO_VERTEX);
        pred_head.fill(NO_VERTEX);
        sigma.fill(0.0);
        dist[s] = 0;
        sigma[s] = 1.0;
        queue[0] = s;
        let mut qh = 0usize;
        let mut qt = 1usize;
        let mut sp = 0usize;
        let mut pred_len = 0usize;

        while qh < qt {
            let v = queue[qh];
            qh += 1;
            stack[sp] = v;
            sp += 1;
            let next_d = dist[v] + 1;
            for &w in graph.row_cols(v) {
                if dist[w] == NO_VERTEX {
                    dist[w] = next_d;
                    queue[qt] = w;
                    qt += 1;
                }
                if dist[w] == next_d {
                    sigma[w] += sigma[v];
                    pred_node[pred_len] = v;
                    pred_next[pred_len] = pred_head[w];
                    pred_head[w] = pred_len;
                    pred_len += 1;
                }
            }
        }
        let preds = PredPool {
            head: pred_head,
            node: pred_node,
            next: pred_next,
        };
        accumulate_dependencies(s, &stack[..sp], &preds, sigma, delta, out);
    }
    scale_betweenness(out, n, undirected, normalized);
    Ok(())
}

/// Computes exact weighted betweenness centrality via Brandes (2001) with indexed binary-heap
/// Dijkstra in $O(|V||E| + |V|^2 \log |V|)$ time with zero heap allocations.
///
/// Reference: `docs/math_specs/engine_graph.md`.
///
/// # Stability
/// Equal-length shortest paths within relative `1e-12` tolerance accumulate multiplicity
/// $\sigma_{st}$; strictly positive edge weights are recommended (zero-weight edges are permitted
/// if acyclic).
///
/// # Domain of Validity
/// `graph` must be square with finite non-negative weights and `out.len() >= nrows`.
#[verified_engine::verified]
pub fn brandes_betweenness_weighted_into(
    graph: CsrView<'_, f64>,
    undirected: bool,
    normalized: bool,
    out: &mut [f64],
    ws: &mut (impl SolverWorkspace + ?Sized),
) -> Result<(), GraphError> {
    let n = validate_square_weighted(graph)?;
    validate_output_len(out.len(), n)?;
    validate_non_negative_weights(graph.values())?;
    out[..n].fill(0.0);
    if n <= 2 {
        return Ok(());
    }

    let m = graph.nnz();
    let mut sub = ws.reborrow();
    let mut cur = sub.cursor();
    let dist = cur.alloc_slice::<f64>(n)?;
    let stack = cur.alloc_slice::<usize>(n)?;
    let pred_head = cur.alloc_slice::<usize>(n)?;
    let pred_node = cur.alloc_slice::<usize>(m)?;
    let pred_next = cur.alloc_slice::<usize>(m)?;
    let sigma = cur.alloc_slice::<f64>(n)?;
    let delta = cur.alloc_slice::<f64>(n)?;
    let heap_keys = cur.alloc_slice::<f64>(n)?;
    let heap_nodes = cur.alloc_slice::<usize>(n)?;
    let heap_pos = cur.alloc_slice::<usize>(n)?;
    let settled = cur.alloc_flags(n)?;
    let mut scratch = WeightedBrandesScratch {
        dist,
        stack,
        pred_head,
        pred_node,
        pred_next,
        sigma,
        settled,
        heap: IndexedMinHeap::new(heap_keys, heap_nodes, heap_pos),
    };

    for s in 0..n {
        let sp = dijkstra_weighted_source(graph, s, &mut scratch)?;
        let preds = PredPool {
            head: scratch.pred_head,
            node: scratch.pred_node,
            next: scratch.pred_next,
        };
        accumulate_dependencies(s, &scratch.stack[..sp], &preds, scratch.sigma, delta, out);
    }
    scale_betweenness(out, n, undirected, normalized);
    Ok(())
}
