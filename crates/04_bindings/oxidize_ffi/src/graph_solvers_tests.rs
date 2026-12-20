// [cite:engine_graph]
use crate::*;

fn slice_f64(s: &[f64]) -> OxidizeSliceF64 {
    OxidizeSliceF64 {
        ptr: s.as_ptr(),
        len: s.len(),
    }
}

fn mut_slice_f64(s: &mut [f64]) -> OxidizeMutSliceF64 {
    OxidizeMutSliceF64 {
        ptr: s.as_mut_ptr(),
        len: s.len(),
    }
}

fn slice_usize(s: &[usize]) -> OxidizeSliceUsize {
    OxidizeSliceUsize {
        ptr: s.as_ptr(),
        len: s.len(),
    }
}

fn mut_slice_usize(s: &mut [usize]) -> OxidizeMutSliceUsize {
    OxidizeMutSliceUsize {
        ptr: s.as_mut_ptr(),
        len: s.len(),
    }
}

#[test]
fn test_ffi_csr_graph_solvers_and_diagnostics() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let rp = [0usize, 2, 3, 3];
    let ci = [1usize, 2, 2];
    let w = [1.5_f64, 5.0, 2.0];
    let mut dist = [0.0_f64; 3];
    let mut parent = [0usize; 3];
    let st = unsafe {
        oxidize_graph_dijkstra_f64(
            3,
            slice_usize(&rp),
            slice_usize(&ci),
            slice_f64(&w),
            0,
            mut_slice_f64(&mut dist),
            mut_slice_usize(&mut parent),
            &mut diag,
        )
    };
    assert_eq!(st, OxidizeStatus::Ok);
    assert!((dist[2] - 3.5).abs() < 1e-12);
    assert_eq!(parent[2], 1);

    let neg_w = [-1.0_f64, 5.0, 2.0];
    let st_neg = unsafe {
        oxidize_graph_dijkstra_f64(
            3,
            slice_usize(&rp),
            slice_usize(&ci),
            slice_f64(&neg_w),
            0,
            mut_slice_f64(&mut dist),
            mut_slice_usize(&mut parent),
            &mut diag,
        )
    };
    assert_eq!(st_neg, OxidizeStatus::InvalidParameter);
    assert_eq!(diag.status, OxidizeStatus::InvalidParameter);

    let f_rp = [0usize, 2, 4, 5, 5];
    let f_ci = [1usize, 2, 2, 3, 3];
    let f_cap = [3.0_f64, 2.0, 1.0, 2.0, 3.0];
    let mut flow = 0.0_f64;
    let st_flow = unsafe {
        oxidize_graph_dinic_max_flow_f64(
            4,
            slice_usize(&f_rp),
            slice_usize(&f_ci),
            slice_f64(&f_cap),
            0,
            3,
            &mut flow,
            &mut diag,
        )
    };
    assert_eq!(st_flow, OxidizeStatus::Ok);
    assert!((flow - 5.0).abs() < 1e-12);
}

#[test]
fn test_ffi_csr_graph_scc_matching_and_brandes() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let mut comp = [0usize; 3];
    let mut n_scc = 0usize;
    let s_rp = [0usize, 1, 3, 3];
    let s_ci = [1usize, 0, 2];
    let st_scc = unsafe {
        oxidize_graph_tarjan_scc(
            3,
            slice_usize(&s_rp),
            slice_usize(&s_ci),
            mut_slice_usize(&mut comp),
            &mut n_scc,
            &mut diag,
        )
    };
    assert_eq!(st_scc, OxidizeStatus::Ok);
    assert_eq!(n_scc, 2);

    let b_rp = [0usize, 2, 3];
    let b_ci = [0usize, 1, 0];
    let (mut ml, mut mr, mut matched) = ([0usize; 2], [0usize; 2], 0usize);
    let st_bm = unsafe {
        oxidize_graph_bipartite_matching(
            2,
            2,
            slice_usize(&b_rp),
            slice_usize(&b_ci),
            mut_slice_usize(&mut ml),
            mut_slice_usize(&mut mr),
            &mut matched,
            &mut diag,
        )
    };
    assert_eq!(st_bm, OxidizeStatus::Ok);
    assert_eq!(matched, 2);

    let p_rp = [0usize, 1, 3, 4];
    let p_ci = [1usize, 0, 2, 1];
    let mut bc = [0.0_f64; 3];
    let st_bc = unsafe {
        oxidize_graph_brandes_betweenness_f64(
            3,
            slice_usize(&p_rp),
            slice_usize(&p_ci),
            true,
            false,
            mut_slice_f64(&mut bc),
            &mut diag,
        )
    };
    assert_eq!(st_bc, OxidizeStatus::Ok);
    assert!((bc[1] - 1.0).abs() < 1e-12);
}
