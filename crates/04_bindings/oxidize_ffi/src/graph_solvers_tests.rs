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

fn c_buf_to_str(buf: &[core::ffi::c_char]) -> &str {
    let bytes: &[u8] = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len()) };
    let nul_pos = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    core::str::from_utf8(&bytes[..nul_pos]).unwrap_or("")
}

#[test]
fn test_ffi_csr_edgeless_graphs_dijkstra_dinic_and_tarjan() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let rp = [0usize, 0, 0, 0];
    let empty_u_cases = [
        OxidizeSliceUsize {
            ptr: core::ptr::null(),
            len: 0,
        },
        slice_usize(&[]),
    ];
    let empty_f_cases = [
        OxidizeSliceF64 {
            ptr: core::ptr::null(),
            len: 0,
        },
        slice_f64(&[]),
    ];
    for (ci, w) in empty_u_cases.into_iter().zip(empty_f_cases) {
        let (mut dist, mut parent) = ([0.0_f64; 3], [0usize; 3]);
        let st_d = unsafe {
            oxidize_graph_dijkstra_f64(
                3,
                slice_usize(&rp),
                ci,
                w,
                0,
                mut_slice_f64(&mut dist),
                mut_slice_usize(&mut parent),
                &mut diag,
            )
        };
        assert_eq!(st_d, OxidizeStatus::Ok);
        assert_eq!(dist[0], 0.0);
        assert!(dist[1].is_infinite());

        let mut flow = -1.0_f64;
        let st_f = unsafe {
            oxidize_graph_dinic_max_flow_f64(3, slice_usize(&rp), ci, w, 0, 2, &mut flow, &mut diag)
        };
        assert_eq!(st_f, OxidizeStatus::Ok);
        assert_eq!(flow, 0.0);

        let (mut comp, mut n_scc) = ([0usize; 3], 0usize);
        let st_s = unsafe {
            oxidize_graph_tarjan_scc(
                3,
                slice_usize(&rp),
                ci,
                mut_slice_usize(&mut comp),
                &mut n_scc,
                &mut diag,
            )
        };
        assert_eq!(st_s, OxidizeStatus::Ok);
        assert_eq!(n_scc, 3);
    }
}

#[test]
fn test_ffi_csr_edgeless_graphs_bipartite_and_brandes() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let rp = [0usize, 0, 0];
    for ci in [
        OxidizeSliceUsize {
            ptr: core::ptr::null(),
            len: 0,
        },
        slice_usize(&[]),
    ] {
        let (mut ml, mut mr, mut matched) = ([0usize; 2], [0usize; 2], 99usize);
        let st_bm = unsafe {
            oxidize_graph_bipartite_matching(
                2,
                2,
                slice_usize(&rp),
                ci,
                mut_slice_usize(&mut ml),
                mut_slice_usize(&mut mr),
                &mut matched,
                &mut diag,
            )
        };
        assert_eq!(st_bm, OxidizeStatus::Ok);
        assert_eq!(matched, 0);

        let mut bc = [1.0_f64; 2];
        let st_bc = unsafe {
            oxidize_graph_brandes_betweenness_f64(
                2,
                slice_usize(&rp),
                ci,
                true,
                false,
                mut_slice_f64(&mut bc),
                &mut diag,
            )
        };
        assert_eq!(st_bc, OxidizeStatus::Ok);
        assert_eq!(bc, [0.0, 0.0]);
    }
}

#[test]
fn test_ffi_csr_cross_type_overlap_dijkstra() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let (mut rp, mut ci, w) = ([0usize, 1, 1], [1usize], [2.0_f64]);
    let (mut dist, mut parent) = ([0.0_f64; 2], [0usize; 2]);
    let rp_as_f64 = OxidizeMutSliceF64 {
        ptr: rp.as_mut_ptr().cast(),
        len: 2,
    };
    let ci_as_f64 = OxidizeMutSliceF64 {
        ptr: ci.as_mut_ptr().cast(),
        len: 1,
    };
    let dist_as_u = OxidizeMutSliceUsize {
        ptr: dist.as_mut_ptr().cast(),
        len: 2,
    };
    let dist_view = OxidizeMutSliceF64 {
        ptr: dist.as_mut_ptr(),
        len: 2,
    };
    let cases = [
        (rp_as_f64, mut_slice_usize(&mut parent)),
        (ci_as_f64, mut_slice_usize(&mut parent)),
        (dist_view, dist_as_u),
    ];
    for (d_out, p_out) in cases {
        let st = unsafe {
            oxidize_graph_dijkstra_f64(
                2,
                slice_usize(&rp),
                slice_usize(&ci),
                slice_f64(&w),
                0,
                d_out,
                p_out,
                &mut diag,
            )
        };
        assert_eq!(st, OxidizeStatus::InvalidParameter);
        assert_eq!(c_buf_to_str(&diag.code), "FFI-006");
    }
}

#[test]
fn test_ffi_csr_cross_type_overlap_brandes() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let (mut rp, mut ci) = ([0usize, 1, 1], [1usize]);
    let cases = [
        OxidizeMutSliceF64 {
            ptr: rp.as_mut_ptr().cast(),
            len: 2,
        },
        OxidizeMutSliceF64 {
            ptr: ci.as_mut_ptr().cast(),
            len: 1,
        },
    ];
    for out_c in cases {
        let st = unsafe {
            oxidize_graph_brandes_betweenness_f64(
                2,
                slice_usize(&rp),
                slice_usize(&ci),
                false,
                false,
                out_c,
                &mut diag,
            )
        };
        assert_eq!(st, OxidizeStatus::InvalidParameter);
        assert_eq!(c_buf_to_str(&diag.code), "FFI-006");
    }
}

#[test]
fn test_ffi_csr_scalar_output_overlap_rejected() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let mut rp = [0usize, 1, 1];
    let ci = [1usize];
    let mut cap = [2.0_f64];

    let st_flow = unsafe {
        oxidize_graph_dinic_max_flow_f64(
            2,
            slice_usize(&rp),
            slice_usize(&ci),
            slice_f64(&cap),
            0,
            1,
            cap.as_mut_ptr(),
            &mut diag,
        )
    };
    assert_eq!(st_flow, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-006");

    let mut comp = [0usize; 2];
    let st_count = unsafe {
        oxidize_graph_tarjan_scc(
            2,
            slice_usize(&rp),
            slice_usize(&ci),
            mut_slice_usize(&mut comp),
            rp.as_mut_ptr(),
            &mut diag,
        )
    };
    assert_eq!(st_count, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-006");

    let (mut ml, mut mr) = ([0usize; 2], [0usize; 2]);
    let st_matched = unsafe {
        oxidize_graph_bipartite_matching(
            2,
            2,
            slice_usize(&rp),
            slice_usize(&ci),
            OxidizeMutSliceUsize {
                ptr: ml.as_mut_ptr(),
                len: ml.len(),
            },
            mut_slice_usize(&mut mr),
            ml.as_mut_ptr(),
            &mut diag,
        )
    };
    assert_eq!(st_matched, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-006");
}

#[test]
fn test_ffi_csr_usize_max_and_panic_guard() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let mut n_scc = 0usize;
    let empty_u = OxidizeSliceUsize {
        ptr: core::ptr::null(),
        len: 0,
    };
    let empty_mut_u = OxidizeMutSliceUsize {
        ptr: core::ptr::null_mut(),
        len: 0,
    };
    let st_max = unsafe {
        oxidize_graph_tarjan_scc(
            usize::MAX,
            empty_u,
            empty_u,
            empty_mut_u,
            &mut n_scc,
            &mut diag,
        )
    };
    assert_eq!(st_max, OxidizeStatus::InvalidDimension);

    let st_panic = unsafe {
        crate::ffi_safety::catch_ffi_panic(&mut diag, || panic!("synthetic FFI boundary panic"))
    };
    assert_eq!(st_panic, OxidizeStatus::InternalError);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-008");
}

#[test]
fn test_ffi_csr_nonfinite_weights_return_csr_004() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let (rp, ci) = ([0usize, 1, 1], [1usize]);
    let (mut dist, mut parent, mut flow) = ([0.0_f64; 2], [0usize; 2], 0.0_f64);
    for bad in [f64::NAN, f64::INFINITY] {
        let w = [bad];
        let st_d = unsafe {
            oxidize_graph_dijkstra_f64(
                2,
                slice_usize(&rp),
                slice_usize(&ci),
                slice_f64(&w),
                0,
                mut_slice_f64(&mut dist),
                mut_slice_usize(&mut parent),
                &mut diag,
            )
        };
        assert_eq!(st_d, OxidizeStatus::NonFiniteInput);
        assert_eq!(c_buf_to_str(&diag.code), "CSR-004");

        let st_f = unsafe {
            oxidize_graph_dinic_max_flow_f64(
                2,
                slice_usize(&rp),
                slice_usize(&ci),
                slice_f64(&w),
                0,
                1,
                &mut flow,
                &mut diag,
            )
        };
        assert_eq!(st_f, OxidizeStatus::NonFiniteInput);
        assert_eq!(c_buf_to_str(&diag.code), "CSR-004");
    }
}

#[test]
fn test_ffi_try_alloc_graph_arena_oom_returns_ffi_009() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    assert!(unsafe { crate::graph_solvers::try_alloc_graph_arena(64, &mut diag) }.is_ok());
    let err = unsafe { crate::graph_solvers::try_alloc_graph_arena(usize::MAX, &mut diag) }
        .expect_err("usize::MAX arena allocation must fail cleanly");
    assert_eq!(err, OxidizeStatus::InternalError);
    assert_eq!(diag.status, OxidizeStatus::InternalError);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-009");
}
