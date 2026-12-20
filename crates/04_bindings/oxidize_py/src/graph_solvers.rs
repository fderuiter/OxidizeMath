//! Zero-copy NumPy CSR graph solver entrypoints detaching the Python GIL during execution.
// [cite:engine_graph]

use crate::errors::{to_py_err, validation_py_err};
use numpy::{PyArray1, PyReadonlyArray1, PyUntypedArrayMethods};
use oxidizemath::engine_graph::{
    CsrStructureView, CsrView, NO_VERTEX, bellman_ford_into, bellman_ford_workspace_bytes,
    bipartite_matching_into, bipartite_matching_workspace_bytes,
    brandes_betweenness_unweighted_into, brandes_unweighted_workspace_bytes, dijkstra_into,
    dijkstra_workspace_bytes, dinic_max_flow_into, dinic_workspace_bytes, pagerank_into,
    pagerank_workspace_bytes, sparse_tarjan_scc_into, sparse_tarjan_scc_workspace_bytes,
};
use oxidizemath::error::Error;
use oxidizemath::math_memory::OwnedByteArena;
use pyo3::prelude::*;

type ShortestPathResult<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<usize>>);
type BipartiteMatchingResult<'py> = (
    usize,
    Bound<'py, PyArray1<usize>>,
    Bound<'py, PyArray1<usize>>,
);

fn borrow_1d_usize<'a>(
    py: Python<'_>,
    arr: &'a PyReadonlyArray1<'_, usize>,
    name: &str,
) -> PyResult<&'a [usize]> {
    if !arr.is_c_contiguous() {
        return Err(validation_py_err(
            py,
            "PY-001",
            &format!("array '{name}' must be C-contiguous for zero-copy borrowing"),
        ));
    }
    arr.as_slice().map_err(|_| {
        validation_py_err(
            py,
            "PY-001",
            &format!("array '{name}' must be C-contiguous for zero-copy borrowing"),
        )
    })
}

fn borrow_1d_f64<'a>(
    py: Python<'_>,
    arr: &'a PyReadonlyArray1<'_, f64>,
    name: &str,
) -> PyResult<&'a [f64]> {
    if !arr.is_c_contiguous() {
        return Err(validation_py_err(
            py,
            "PY-001",
            &format!("array '{name}' must be C-contiguous for zero-copy borrowing"),
        ));
    }
    arr.as_slice().map_err(|_| {
        validation_py_err(
            py,
            "PY-001",
            &format!("array '{name}' must be C-contiguous for zero-copy borrowing"),
        )
    })
}

/// Computes single-source shortest paths on a non-negative weighted CSR graph via Dijkstra.
#[pyfunction]
pub fn graph_dijkstra<'py>(
    py: Python<'py>,
    num_nodes: usize,
    row_ptr: PyReadonlyArray1<'py, usize>,
    col_ind: PyReadonlyArray1<'py, usize>,
    weights: PyReadonlyArray1<'py, f64>,
    source: usize,
) -> PyResult<ShortestPathResult<'py>> {
    let rp = borrow_1d_usize(py, &row_ptr, "row_ptr")?;
    let ci = borrow_1d_usize(py, &col_ind, "col_ind")?;
    let w = borrow_1d_f64(py, &weights, "weights")?;
    let (dist, parent) = py
        .detach(|| -> Result<(Vec<f64>, Vec<usize>), Error> {
            let view = CsrView::try_new(num_nodes, num_nodes, rp, ci, w)
                .map_err(oxidizemath::engine_graph::GraphError::from)?;
            let mut dist = vec![f64::INFINITY; num_nodes];
            let mut parent = vec![NO_VERTEX; num_nodes];
            let mut arena = OwnedByteArena::with_capacity(dijkstra_workspace_bytes(num_nodes));
            dijkstra_into(view, source, &mut dist, &mut parent, &mut arena)?;
            Ok((dist, parent))
        })
        .map_err(|e| to_py_err(py, &e))?;
    Ok((PyArray1::from_vec(py, dist), PyArray1::from_vec(py, parent)))
}

/// Computes single-source shortest paths on a signed-weight CSR graph via Bellman-Ford.
#[pyfunction]
pub fn graph_bellman_ford<'py>(
    py: Python<'py>,
    num_nodes: usize,
    row_ptr: PyReadonlyArray1<'py, usize>,
    col_ind: PyReadonlyArray1<'py, usize>,
    weights: PyReadonlyArray1<'py, f64>,
    source: usize,
) -> PyResult<ShortestPathResult<'py>> {
    let rp = borrow_1d_usize(py, &row_ptr, "row_ptr")?;
    let ci = borrow_1d_usize(py, &col_ind, "col_ind")?;
    let w = borrow_1d_f64(py, &weights, "weights")?;
    let (dist, parent) = py
        .detach(|| -> Result<(Vec<f64>, Vec<usize>), Error> {
            let view = CsrView::try_new(num_nodes, num_nodes, rp, ci, w)
                .map_err(oxidizemath::engine_graph::GraphError::from)?;
            let mut dist = vec![f64::INFINITY; num_nodes];
            let mut parent = vec![NO_VERTEX; num_nodes];
            let mut arena = OwnedByteArena::with_capacity(bellman_ford_workspace_bytes(num_nodes));
            bellman_ford_into(view, source, &mut dist, &mut parent, &mut arena)?;
            Ok((dist, parent))
        })
        .map_err(|e| to_py_err(py, &e))?;
    Ok((PyArray1::from_vec(py, dist), PyArray1::from_vec(py, parent)))
}

/// Computes maximum $s$-$t$ flow on a directed capacity CSR graph via Dinic's algorithm.
#[pyfunction]
pub fn graph_dinic_max_flow<'py>(
    py: Python<'py>,
    num_nodes: usize,
    row_ptr: PyReadonlyArray1<'py, usize>,
    col_ind: PyReadonlyArray1<'py, usize>,
    capacities: PyReadonlyArray1<'py, f64>,
    source: usize,
    sink: usize,
) -> PyResult<f64> {
    let rp = borrow_1d_usize(py, &row_ptr, "row_ptr")?;
    let ci = borrow_1d_usize(py, &col_ind, "col_ind")?;
    let cap = borrow_1d_f64(py, &capacities, "capacities")?;
    py.detach(|| -> Result<f64, Error> {
        let view = CsrView::try_new(num_nodes, num_nodes, rp, ci, cap)
            .map_err(oxidizemath::engine_graph::GraphError::from)?;
        let mut arena = OwnedByteArena::with_capacity(dinic_workspace_bytes(num_nodes, ci.len()));
        Ok(dinic_max_flow_into(view, source, sink, None, &mut arena)?)
    })
    .map_err(|e| to_py_err(py, &e))
}

/// Computes maximum cardinality bipartite matching via Hopcroft-Karp.
#[pyfunction]
pub fn graph_bipartite_matching<'py>(
    py: Python<'py>,
    n_left: usize,
    n_right: usize,
    row_ptr: PyReadonlyArray1<'py, usize>,
    col_ind: PyReadonlyArray1<'py, usize>,
) -> PyResult<BipartiteMatchingResult<'py>> {
    let rp = borrow_1d_usize(py, &row_ptr, "row_ptr")?;
    let ci = borrow_1d_usize(py, &col_ind, "col_ind")?;
    let (card, match_left, match_right) = py
        .detach(|| -> Result<(usize, Vec<usize>, Vec<usize>), Error> {
            let view = CsrStructureView::try_new(n_left, n_right, rp, ci)
                .map_err(oxidizemath::engine_graph::GraphError::from)?;
            let mut match_left = vec![NO_VERTEX; n_left];
            let mut match_right = vec![NO_VERTEX; n_right];
            let mut arena =
                OwnedByteArena::with_capacity(bipartite_matching_workspace_bytes(n_left));
            let card =
                bipartite_matching_into(view, &mut match_left, &mut match_right, &mut arena)?;
            Ok((card, match_left, match_right))
        })
        .map_err(|e| to_py_err(py, &e))?;
    Ok((
        card,
        PyArray1::from_vec(py, match_left),
        PyArray1::from_vec(py, match_right),
    ))
}

/// Computes strongly connected components in $O(|V| + |E|)$ time via sparse Tarjan SCC.
#[pyfunction]
pub fn graph_tarjan_scc<'py>(
    py: Python<'py>,
    num_nodes: usize,
    row_ptr: PyReadonlyArray1<'py, usize>,
    col_ind: PyReadonlyArray1<'py, usize>,
) -> PyResult<(usize, Bound<'py, PyArray1<usize>>)> {
    let rp = borrow_1d_usize(py, &row_ptr, "row_ptr")?;
    let ci = borrow_1d_usize(py, &col_ind, "col_ind")?;
    let (count, comp) = py
        .detach(|| -> Result<(usize, Vec<usize>), Error> {
            let view = CsrStructureView::try_new(num_nodes, num_nodes, rp, ci)
                .map_err(oxidizemath::engine_graph::GraphError::from)?;
            let mut comp = vec![0usize; num_nodes];
            let mut arena =
                OwnedByteArena::with_capacity(sparse_tarjan_scc_workspace_bytes(num_nodes));
            let count = sparse_tarjan_scc_into(view, &mut comp, &mut arena)?;
            Ok((count, comp))
        })
        .map_err(|e| to_py_err(py, &e))?;
    Ok((count, PyArray1::from_vec(py, comp)))
}

/// Computes exact unweighted Brandes betweenness centrality in $O(|V||E|)$ time.
#[pyfunction]
#[pyo3(signature = (num_nodes, row_ptr, col_ind, undirected=false, normalized=false))]
pub fn graph_brandes_betweenness<'py>(
    py: Python<'py>,
    num_nodes: usize,
    row_ptr: PyReadonlyArray1<'py, usize>,
    col_ind: PyReadonlyArray1<'py, usize>,
    undirected: bool,
    normalized: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let rp = borrow_1d_usize(py, &row_ptr, "row_ptr")?;
    let ci = borrow_1d_usize(py, &col_ind, "col_ind")?;
    let out = py
        .detach(|| -> Result<Vec<f64>, Error> {
            let view = CsrStructureView::try_new(num_nodes, num_nodes, rp, ci)
                .map_err(oxidizemath::engine_graph::GraphError::from)?;
            let mut out = vec![0.0; num_nodes];
            let mut arena = OwnedByteArena::with_capacity(brandes_unweighted_workspace_bytes(
                num_nodes,
                ci.len(),
            ));
            brandes_betweenness_unweighted_into(
                view, undirected, normalized, &mut out, &mut arena,
            )?;
            Ok(out)
        })
        .map_err(|e| to_py_err(py, &e))?;
    Ok(PyArray1::from_vec(py, out))
}

/// Computes power-iteration PageRank with dangling-node redistribution.
#[pyfunction]
#[pyo3(signature = (num_nodes, row_ptr, col_ind, damping=0.85, tol=1e-9, max_iters=200))]
pub fn graph_pagerank<'py>(
    py: Python<'py>,
    num_nodes: usize,
    row_ptr: PyReadonlyArray1<'py, usize>,
    col_ind: PyReadonlyArray1<'py, usize>,
    damping: f64,
    tol: f64,
    max_iters: usize,
) -> PyResult<(Bound<'py, PyArray1<f64>>, usize, bool)> {
    let rp = borrow_1d_usize(py, &row_ptr, "row_ptr")?;
    let ci = borrow_1d_usize(py, &col_ind, "col_ind")?;
    let (ranks, iterations, converged) = py
        .detach(|| -> Result<(Vec<f64>, usize, bool), Error> {
            let view = CsrStructureView::try_new(num_nodes, num_nodes, rp, ci)
                .map_err(oxidizemath::engine_graph::GraphError::from)?;
            let mut ranks = vec![0.0; num_nodes];
            let mut arena = OwnedByteArena::with_capacity(pagerank_workspace_bytes(num_nodes));
            let report = pagerank_into(view, damping, tol, max_iters, &mut ranks, &mut arena)?;
            Ok((ranks, report.iterations, report.converged))
        })
        .map_err(|e| to_py_err(py, &e))?;
    Ok((PyArray1::from_vec(py, ranks), iterations, converged))
}

/// Registers all CSR graph solver functions on the `_oxidize_py` module.
pub fn register_graph_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(graph_dijkstra, m)?)?;
    m.add_function(wrap_pyfunction!(graph_bellman_ford, m)?)?;
    m.add_function(wrap_pyfunction!(graph_dinic_max_flow, m)?)?;
    m.add_function(wrap_pyfunction!(graph_bipartite_matching, m)?)?;
    m.add_function(wrap_pyfunction!(graph_tarjan_scc, m)?)?;
    m.add_function(wrap_pyfunction!(graph_brandes_betweenness, m)?)?;
    m.add_function(wrap_pyfunction!(graph_pagerank, m)?)?;
    Ok(())
}
