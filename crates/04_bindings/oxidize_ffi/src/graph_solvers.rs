//! C ABI CSR graph solver entrypoints wrapping `oxidizemath::engine_graph`.
// [cite:engine_graph]

use crate::ffi_safety::{
    MemorySpan, SliceLengthPolicy, catch_ffi_panic, check_spans_disjoint, raw_const_slice,
    raw_mut_slice, validate_out_ptr_meta, validate_raw_slice_meta, write_boundary_err,
    write_solver_err,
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

pub(crate) unsafe fn try_alloc_graph_arena(
    byte_capacity: usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<OwnedByteArena, OxidizeStatus> {
    OwnedByteArena::try_with_capacity(byte_capacity).map_err(|_| unsafe {
        write_boundary_err(
            diag_out,
            OxidizeStatus::InternalError,
            "FFI-009",
            "failed to allocate graph solver workspace arena",
        )
    })
}

type DijkstraBuffers<'a> = (
    &'a [usize],
    &'a [usize],
    &'a [f64],
    &'a mut [f64],
    &'a mut [usize],
);

unsafe fn validate_dijkstra_buffers<'a>(
    row_ptr: OxidizeSliceUsize,
    col_ind: OxidizeSliceUsize,
    weights: OxidizeSliceF64,
    dist_out: OxidizeMutSliceF64,
    parent_out: OxidizeMutSliceUsize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<DijkstraBuffers<'a>, OxidizeStatus> {
    let allow = SliceLengthPolicy::AllowEmpty;
    validate_raw_slice_meta(row_ptr.ptr, row_ptr.len, allow, false, diag_out)?;
    validate_raw_slice_meta(col_ind.ptr, col_ind.len, allow, false, diag_out)?;
    validate_raw_slice_meta(weights.ptr, weights.len, allow, false, diag_out)?;
    validate_raw_slice_meta(
        dist_out.ptr.cast_const(),
        dist_out.len,
        allow,
        true,
        diag_out,
    )?;
    validate_raw_slice_meta(
        parent_out.ptr.cast_const(),
        parent_out.len,
        allow,
        true,
        diag_out,
    )?;
    let inputs = [
        MemorySpan::from_slice(row_ptr.ptr, row_ptr.len, false, diag_out)?,
        MemorySpan::from_slice(col_ind.ptr, col_ind.len, false, diag_out)?,
        MemorySpan::from_slice(weights.ptr, weights.len, false, diag_out)?,
    ];
    let outputs = [
        MemorySpan::from_slice(dist_out.ptr.cast_const(), dist_out.len, true, diag_out)?,
        MemorySpan::from_slice(parent_out.ptr.cast_const(), parent_out.len, true, diag_out)?,
    ];
    unsafe { check_spans_disjoint(&inputs, &outputs, diag_out) }?;
    Ok((
        unsafe { raw_const_slice(row_ptr.ptr, row_ptr.len) },
        unsafe { raw_const_slice(col_ind.ptr, col_ind.len) },
        unsafe { raw_const_slice(weights.ptr, weights.len) },
        unsafe { raw_mut_slice(dist_out.ptr, dist_out.len) },
        unsafe { raw_mut_slice(parent_out.ptr, parent_out.len) },
    ))
}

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
    unsafe {
        catch_ffi_panic(diag_out, || {
            let (rp, ci, w, dist, parent) = match validate_dijkstra_buffers(
                row_ptr, col_ind, weights, dist_out, parent_out, diag_out,
            ) {
                Ok(bufs) => bufs,
                Err(st) => return st,
            };
            let view =
                match CsrView::try_new(num_nodes, num_nodes, rp, ci, w).map_err(GraphError::from) {
                    Ok(v) => v,
                    Err(e) => return write_solver_err(diag_out, &Error::from(e)),
                };
            let mut arena =
                match try_alloc_graph_arena(dijkstra_workspace_bytes(num_nodes), diag_out) {
                    Ok(a) => a,
                    Err(st) => return st,
                };
            match dijkstra_into(view, source, dist, parent, &mut arena) {
                Ok(()) => {
                    oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(e) => write_solver_err(diag_out, &Error::from(e)),
            }
        })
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
    unsafe {
        catch_ffi_panic(diag_out, || {
            let allow = SliceLengthPolicy::AllowEmpty;
            if let Err(st) =
                validate_raw_slice_meta(row_ptr.ptr, row_ptr.len, allow, false, diag_out)
                    .and_then(|()| {
                        validate_raw_slice_meta(col_ind.ptr, col_ind.len, allow, false, diag_out)
                    })
                    .and_then(|()| {
                        validate_raw_slice_meta(
                            capacities.ptr,
                            capacities.len,
                            allow,
                            false,
                            diag_out,
                        )
                    })
                    .and_then(|()| validate_out_ptr_meta(flow_out, diag_out))
            {
                return st;
            }
            let inputs = match (
                MemorySpan::from_slice(row_ptr.ptr, row_ptr.len, false, diag_out),
                MemorySpan::from_slice(col_ind.ptr, col_ind.len, false, diag_out),
                MemorySpan::from_slice(capacities.ptr, capacities.len, false, diag_out),
            ) {
                (Ok(a), Ok(b), Ok(c)) => [a, b, c],
                (Err(st), _, _) | (_, Err(st), _) | (_, _, Err(st)) => return st,
            };
            let outputs = [MemorySpan::from_ptr(flow_out.cast_const())];
            if let Err(st) = check_spans_disjoint(&inputs, &outputs, diag_out) {
                return st;
            }
            let rp = raw_const_slice(row_ptr.ptr, row_ptr.len);
            let ci = raw_const_slice(col_ind.ptr, col_ind.len);
            let cap = raw_const_slice(capacities.ptr, capacities.len);
            let out = &mut *flow_out;
            let view = match CsrView::try_new(num_nodes, num_nodes, rp, ci, cap)
                .map_err(GraphError::from)
            {
                Ok(v) => v,
                Err(e) => return write_solver_err(diag_out, &Error::from(e)),
            };
            let mut arena =
                match try_alloc_graph_arena(dinic_workspace_bytes(num_nodes, ci.len()), diag_out) {
                    Ok(a) => a,
                    Err(st) => return st,
                };
            match dinic_max_flow_into(view, source, sink, None, &mut arena) {
                Ok(flow) => {
                    *out = flow;
                    oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(e) => write_solver_err(diag_out, &Error::from(e)),
            }
        })
    }
}

type TarjanBuffers<'a> = (&'a [usize], &'a [usize], &'a mut [usize], &'a mut usize);

unsafe fn validate_tarjan_buffers<'a>(
    row_ptr: OxidizeSliceUsize,
    col_ind: OxidizeSliceUsize,
    comp_out: OxidizeMutSliceUsize,
    count_out: *mut usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<TarjanBuffers<'a>, OxidizeStatus> {
    let allow = SliceLengthPolicy::AllowEmpty;
    validate_raw_slice_meta(row_ptr.ptr, row_ptr.len, allow, false, diag_out)?;
    validate_raw_slice_meta(col_ind.ptr, col_ind.len, allow, false, diag_out)?;
    validate_raw_slice_meta(
        comp_out.ptr.cast_const(),
        comp_out.len,
        allow,
        true,
        diag_out,
    )?;
    validate_out_ptr_meta(count_out, diag_out)?;
    let inputs = [
        MemorySpan::from_slice(row_ptr.ptr, row_ptr.len, false, diag_out)?,
        MemorySpan::from_slice(col_ind.ptr, col_ind.len, false, diag_out)?,
    ];
    let outputs = [
        MemorySpan::from_slice(comp_out.ptr.cast_const(), comp_out.len, true, diag_out)?,
        MemorySpan::from_ptr(count_out.cast_const()),
    ];
    unsafe { check_spans_disjoint(&inputs, &outputs, diag_out) }?;
    Ok((
        unsafe { raw_const_slice(row_ptr.ptr, row_ptr.len) },
        unsafe { raw_const_slice(col_ind.ptr, col_ind.len) },
        unsafe { raw_mut_slice(comp_out.ptr, comp_out.len) },
        unsafe { &mut *count_out },
    ))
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
    unsafe {
        catch_ffi_panic(diag_out, || {
            let (rp, ci, comp, count) =
                match validate_tarjan_buffers(row_ptr, col_ind, comp_out, count_out, diag_out) {
                    Ok(bufs) => bufs,
                    Err(st) => return st,
                };
            let view = match CsrStructureView::try_new(num_nodes, num_nodes, rp, ci)
                .map_err(GraphError::from)
            {
                Ok(v) => v,
                Err(e) => return write_solver_err(diag_out, &Error::from(e)),
            };
            let mut arena =
                match try_alloc_graph_arena(sparse_tarjan_scc_workspace_bytes(num_nodes), diag_out)
                {
                    Ok(a) => a,
                    Err(st) => return st,
                };
            match sparse_tarjan_scc_into(view, comp, &mut arena) {
                Ok(n_scc) => {
                    *count = n_scc;
                    oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(e) => write_solver_err(diag_out, &Error::from(e)),
            }
        })
    }
}

type BipartiteBuffers<'a> = (
    &'a [usize],
    &'a [usize],
    &'a mut [usize],
    &'a mut [usize],
    &'a mut usize,
);

unsafe fn validate_bipartite_buffers<'a>(
    row_ptr: OxidizeSliceUsize,
    col_ind: OxidizeSliceUsize,
    match_left_out: OxidizeMutSliceUsize,
    match_right_out: OxidizeMutSliceUsize,
    matched_out: *mut usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<BipartiteBuffers<'a>, OxidizeStatus> {
    let allow = SliceLengthPolicy::AllowEmpty;
    validate_raw_slice_meta(row_ptr.ptr, row_ptr.len, allow, false, diag_out)?;
    validate_raw_slice_meta(col_ind.ptr, col_ind.len, allow, false, diag_out)?;
    validate_raw_slice_meta(
        match_left_out.ptr.cast_const(),
        match_left_out.len,
        allow,
        true,
        diag_out,
    )?;
    validate_raw_slice_meta(
        match_right_out.ptr.cast_const(),
        match_right_out.len,
        allow,
        true,
        diag_out,
    )?;
    validate_out_ptr_meta(matched_out, diag_out)?;
    let inputs = [
        MemorySpan::from_slice(row_ptr.ptr, row_ptr.len, false, diag_out)?,
        MemorySpan::from_slice(col_ind.ptr, col_ind.len, false, diag_out)?,
    ];
    let outputs = [
        MemorySpan::from_slice(
            match_left_out.ptr.cast_const(),
            match_left_out.len,
            true,
            diag_out,
        )?,
        MemorySpan::from_slice(
            match_right_out.ptr.cast_const(),
            match_right_out.len,
            true,
            diag_out,
        )?,
        MemorySpan::from_ptr(matched_out.cast_const()),
    ];
    unsafe { check_spans_disjoint(&inputs, &outputs, diag_out) }?;
    Ok((
        unsafe { raw_const_slice(row_ptr.ptr, row_ptr.len) },
        unsafe { raw_const_slice(col_ind.ptr, col_ind.len) },
        unsafe { raw_mut_slice(match_left_out.ptr, match_left_out.len) },
        unsafe { raw_mut_slice(match_right_out.ptr, match_right_out.len) },
        unsafe { &mut *matched_out },
    ))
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
    unsafe {
        catch_ffi_panic(diag_out, || {
            let (rp, ci, ml, mr, matched) = match validate_bipartite_buffers(
                row_ptr,
                col_ind,
                match_left_out,
                match_right_out,
                matched_out,
                diag_out,
            ) {
                Ok(bufs) => bufs,
                Err(st) => return st,
            };
            let view = match CsrStructureView::try_new(n_left, n_right, rp, ci)
                .map_err(GraphError::from)
            {
                Ok(v) => v,
                Err(e) => return write_solver_err(diag_out, &Error::from(e)),
            };
            let mut arena =
                match try_alloc_graph_arena(bipartite_matching_workspace_bytes(n_left), diag_out) {
                    Ok(a) => a,
                    Err(st) => return st,
                };
            match bipartite_matching_into(view, ml, mr, &mut arena) {
                Ok(card) => {
                    *matched = card;
                    oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(e) => write_solver_err(diag_out, &Error::from(e)),
            }
        })
    }
}

type BrandesBuffers<'a> = (&'a [usize], &'a [usize], &'a mut [f64]);

unsafe fn validate_brandes_buffers<'a>(
    row_ptr: OxidizeSliceUsize,
    col_ind: OxidizeSliceUsize,
    out_centrality: OxidizeMutSliceF64,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<BrandesBuffers<'a>, OxidizeStatus> {
    let allow = SliceLengthPolicy::AllowEmpty;
    validate_raw_slice_meta(row_ptr.ptr, row_ptr.len, allow, false, diag_out)?;
    validate_raw_slice_meta(col_ind.ptr, col_ind.len, allow, false, diag_out)?;
    validate_raw_slice_meta(
        out_centrality.ptr.cast_const(),
        out_centrality.len,
        allow,
        true,
        diag_out,
    )?;
    let inputs = [
        MemorySpan::from_slice(row_ptr.ptr, row_ptr.len, false, diag_out)?,
        MemorySpan::from_slice(col_ind.ptr, col_ind.len, false, diag_out)?,
    ];
    let outputs = [MemorySpan::from_slice(
        out_centrality.ptr.cast_const(),
        out_centrality.len,
        true,
        diag_out,
    )?];
    unsafe { check_spans_disjoint(&inputs, &outputs, diag_out) }?;
    Ok((
        unsafe { raw_const_slice(row_ptr.ptr, row_ptr.len) },
        unsafe { raw_const_slice(col_ind.ptr, col_ind.len) },
        unsafe { raw_mut_slice(out_centrality.ptr, out_centrality.len) },
    ))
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
    unsafe {
        catch_ffi_panic(diag_out, || {
            let (rp, ci, out) =
                match validate_brandes_buffers(row_ptr, col_ind, out_centrality, diag_out) {
                    Ok(bufs) => bufs,
                    Err(st) => return st,
                };
            let view = match CsrStructureView::try_new(num_nodes, num_nodes, rp, ci)
                .map_err(GraphError::from)
            {
                Ok(v) => v,
                Err(e) => return write_solver_err(diag_out, &Error::from(e)),
            };
            let mut arena = match try_alloc_graph_arena(
                brandes_unweighted_workspace_bytes(num_nodes, ci.len()),
                diag_out,
            ) {
                Ok(a) => a,
                Err(st) => return st,
            };
            match brandes_betweenness_unweighted_into(view, undirected, normalized, out, &mut arena)
            {
                Ok(()) => {
                    oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(e) => write_solver_err(diag_out, &Error::from(e)),
            }
        })
    }
}

#[cfg(test)]
#[path = "graph_solvers_tests.rs"]
mod tests;
