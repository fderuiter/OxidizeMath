//! C ABI CSR graph solver entrypoints wrapping `oxidizemath::engine_graph`.
// [cite:engine_graph]

use crate::ffi_safety::{
    check_no_overlap, validate_const_slice, validate_mut_slice, validate_out_ptr, write_solver_err,
};
use crate::solvers::oxidize_diagnostic_clear;
use crate::types::{
    OxidizeDiagnosticBuffer, OxidizeMutSliceF64, OxidizeMutSliceUsize, OxidizeSliceF64,
    OxidizeSliceUsize, OxidizeStatus,
};
use oxidizemath::engine_graph::{
    CsrStructureView, CsrView, GraphError, bipartite_matching_into,
    bipartite_matching_workspace_bytes, brandes_betweenness_unweighted_into,
    brandes_unweighted_workspace_bytes, dijkstra_into, dijkstra_workspace_bytes,
    dinic_max_flow_into, dinic_workspace_bytes, sparse_tarjan_scc_into,
    sparse_tarjan_scc_workspace_bytes,
};
use oxidizemath::error::Error;
use oxidizemath::math_memory::OwnedByteArena;

/// Computes single-source shortest paths on a non-negative weighted CSR graph via Dijkstra.
///
/// # Safety
/// All slice views must reference valid contiguous buffers for their declared lengths, output
/// slices must not alias input slices, and `diag_out` must either be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_graph_dijkstra_f64(
    num_nodes: usize,
    row_ptr: OxidizeSliceUsize,
    col_ind: OxidizeSliceUsize,
    weights: OxidizeSliceF64,
    source: usize,
    dist_out: OxidizeMutSliceF64,
    parent_out: OxidizeMutSliceUsize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let rp = match unsafe { validate_const_slice(row_ptr.ptr, row_ptr.len, "row_ptr", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let ci = match unsafe { validate_const_slice(col_ind.ptr, col_ind.len, "col_ind", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let w = match unsafe { validate_const_slice(weights.ptr, weights.len, "weights", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    if let Err(st) = unsafe {
        check_no_overlap(
            dist_out.ptr,
            dist_out.len,
            &[(weights.ptr, weights.len)],
            diag_out,
        )
    } {
        return st;
    }
    if let Err(st) = unsafe {
        check_no_overlap(
            parent_out.ptr,
            parent_out.len,
            &[(row_ptr.ptr, row_ptr.len), (col_ind.ptr, col_ind.len)],
            diag_out,
        )
    } {
        return st;
    }
    let dist = match unsafe { validate_mut_slice(dist_out.ptr, dist_out.len, "dist", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let parent =
        match unsafe { validate_mut_slice(parent_out.ptr, parent_out.len, "parent", diag_out) } {
            Ok(s) => s,
            Err(st) => return st,
        };
    let view = match CsrView::try_new(num_nodes, num_nodes, rp, ci, w).map_err(GraphError::from) {
        Ok(v) => v,
        Err(e) => return unsafe { write_solver_err(diag_out, &Error::from(e)) },
    };
    let mut arena = OwnedByteArena::with_capacity(dijkstra_workspace_bytes(num_nodes));
    match dijkstra_into(view, source, dist, parent, &mut arena) {
        Ok(()) => {
            unsafe { oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(e) => unsafe { write_solver_err(diag_out, &Error::from(e)) },
    }
}

/// Computes maximum $s$-$t$ flow on a directed capacity CSR graph via Dinic's algorithm.
///
/// # Safety
/// All slice views must reference valid contiguous buffers, `flow_out` must be a valid writable
/// pointer, and `diag_out` must either be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_graph_dinic_max_flow_f64(
    num_nodes: usize,
    row_ptr: OxidizeSliceUsize,
    col_ind: OxidizeSliceUsize,
    capacities: OxidizeSliceF64,
    source: usize,
    sink: usize,
    flow_out: *mut f64,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let rp = match unsafe { validate_const_slice(row_ptr.ptr, row_ptr.len, "row_ptr", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let ci = match unsafe { validate_const_slice(col_ind.ptr, col_ind.len, "col_ind", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let cap = match unsafe {
        validate_const_slice(capacities.ptr, capacities.len, "capacities", diag_out)
    } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let out = match unsafe { validate_out_ptr(flow_out, diag_out) } {
        Ok(r) => r,
        Err(st) => return st,
    };
    let view = match CsrView::try_new(num_nodes, num_nodes, rp, ci, cap).map_err(GraphError::from) {
        Ok(v) => v,
        Err(e) => return unsafe { write_solver_err(diag_out, &Error::from(e)) },
    };
    let mut arena = OwnedByteArena::with_capacity(dinic_workspace_bytes(num_nodes, ci.len()));
    match dinic_max_flow_into(view, source, sink, None, &mut arena) {
        Ok(flow) => {
            *out = flow;
            unsafe { oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(e) => unsafe { write_solver_err(diag_out, &Error::from(e)) },
    }
}

/// Computes strongly connected components in $O(|V| + |E|)$ time via sparse Tarjan SCC.
///
/// # Safety
/// All slice views must reference valid contiguous buffers, `comp_out` must not alias inputs,
/// `count_out` must be writable, and `diag_out` must either be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_graph_tarjan_scc(
    num_nodes: usize,
    row_ptr: OxidizeSliceUsize,
    col_ind: OxidizeSliceUsize,
    comp_out: OxidizeMutSliceUsize,
    count_out: *mut usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let rp = match unsafe { validate_const_slice(row_ptr.ptr, row_ptr.len, "row_ptr", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let ci = match unsafe { validate_const_slice(col_ind.ptr, col_ind.len, "col_ind", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    if let Err(st) = unsafe {
        check_no_overlap(
            comp_out.ptr,
            comp_out.len,
            &[(row_ptr.ptr, row_ptr.len), (col_ind.ptr, col_ind.len)],
            diag_out,
        )
    } {
        return st;
    }
    let comp = match unsafe { validate_mut_slice(comp_out.ptr, comp_out.len, "comp", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let count = match unsafe { validate_out_ptr(count_out, diag_out) } {
        Ok(r) => r,
        Err(st) => return st,
    };
    let view =
        match CsrStructureView::try_new(num_nodes, num_nodes, rp, ci).map_err(GraphError::from) {
            Ok(v) => v,
            Err(e) => return unsafe { write_solver_err(diag_out, &Error::from(e)) },
        };
    let mut arena = OwnedByteArena::with_capacity(sparse_tarjan_scc_workspace_bytes(num_nodes));
    match sparse_tarjan_scc_into(view, comp, &mut arena) {
        Ok(n_scc) => {
            *count = n_scc;
            unsafe { oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(e) => unsafe { write_solver_err(diag_out, &Error::from(e)) },
    }
}

type BipartiteBuffers<'a> = (&'a [usize], &'a [usize], &'a mut [usize], &'a mut [usize]);

unsafe fn validate_bipartite_buffers<'a>(
    row_ptr: OxidizeSliceUsize,
    col_ind: OxidizeSliceUsize,
    match_left_out: OxidizeMutSliceUsize,
    match_right_out: OxidizeMutSliceUsize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<BipartiteBuffers<'a>, OxidizeStatus> {
    let rp = unsafe { validate_const_slice(row_ptr.ptr, row_ptr.len, "row_ptr", diag_out) }?;
    let ci = unsafe { validate_const_slice(col_ind.ptr, col_ind.len, "col_ind", diag_out) }?;
    let ml_inputs = [
        (row_ptr.ptr, row_ptr.len),
        (col_ind.ptr, col_ind.len),
        (match_right_out.ptr.cast_const(), match_right_out.len),
    ];
    unsafe { check_no_overlap(match_left_out.ptr, match_left_out.len, &ml_inputs, diag_out) }?;
    unsafe {
        check_no_overlap(
            match_right_out.ptr,
            match_right_out.len,
            &[(row_ptr.ptr, row_ptr.len), (col_ind.ptr, col_ind.len)],
            diag_out,
        )
    }?;
    let ml = unsafe {
        validate_mut_slice(
            match_left_out.ptr,
            match_left_out.len,
            "match_left",
            diag_out,
        )
    }?;
    let mr = unsafe {
        validate_mut_slice(
            match_right_out.ptr,
            match_right_out.len,
            "match_right",
            diag_out,
        )
    }?;
    Ok((rp, ci, ml, mr))
}

/// Computes maximum cardinality bipartite matching via Hopcroft-Karp.
///
/// # Safety
/// All slice views must reference valid contiguous buffers, output slices must be disjoint from
/// inputs and each other, `matched_out` must be writable, and `diag_out` must be null or writable.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn oxidize_graph_bipartite_matching(
    n_left: usize,
    n_right: usize,
    row_ptr: OxidizeSliceUsize,
    col_ind: OxidizeSliceUsize,
    match_left_out: OxidizeMutSliceUsize,
    match_right_out: OxidizeMutSliceUsize,
    matched_out: *mut usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let (rp, ci, ml, mr) = match unsafe {
        validate_bipartite_buffers(row_ptr, col_ind, match_left_out, match_right_out, diag_out)
    } {
        Ok(bufs) => bufs,
        Err(st) => return st,
    };
    let matched = match unsafe { validate_out_ptr(matched_out, diag_out) } {
        Ok(r) => r,
        Err(st) => return st,
    };
    let view = match CsrStructureView::try_new(n_left, n_right, rp, ci).map_err(GraphError::from) {
        Ok(v) => v,
        Err(e) => return unsafe { write_solver_err(diag_out, &Error::from(e)) },
    };
    let mut arena = OwnedByteArena::with_capacity(bipartite_matching_workspace_bytes(n_left));
    match bipartite_matching_into(view, ml, mr, &mut arena) {
        Ok(card) => {
            *matched = card;
            unsafe { oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(e) => unsafe { write_solver_err(diag_out, &Error::from(e)) },
    }
}

/// Computes exact unweighted Brandes betweenness centrality in $O(|V||E|)$ time.
///
/// # Safety
/// All slice views must reference valid contiguous buffers, and `diag_out` must either be null or
/// point to a valid writable `OxidizeDiagnosticBuffer`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_graph_brandes_betweenness_f64(
    num_nodes: usize,
    row_ptr: OxidizeSliceUsize,
    col_ind: OxidizeSliceUsize,
    undirected: bool,
    normalized: bool,
    out_centrality: OxidizeMutSliceF64,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let rp = match unsafe { validate_const_slice(row_ptr.ptr, row_ptr.len, "row_ptr", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let ci = match unsafe { validate_const_slice(col_ind.ptr, col_ind.len, "col_ind", diag_out) } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let out = match unsafe {
        validate_mut_slice(out_centrality.ptr, out_centrality.len, "out", diag_out)
    } {
        Ok(s) => s,
        Err(st) => return st,
    };
    let view =
        match CsrStructureView::try_new(num_nodes, num_nodes, rp, ci).map_err(GraphError::from) {
            Ok(v) => v,
            Err(e) => return unsafe { write_solver_err(diag_out, &Error::from(e)) },
        };
    let mut arena =
        OwnedByteArena::with_capacity(brandes_unweighted_workspace_bytes(num_nodes, ci.len()));
    match brandes_betweenness_unweighted_into(view, undirected, normalized, out, &mut arena) {
        Ok(()) => {
            unsafe { oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(e) => unsafe { write_solver_err(diag_out, &Error::from(e)) },
    }
}

#[cfg(test)]
#[path = "graph_solvers_tests.rs"]
mod tests;
