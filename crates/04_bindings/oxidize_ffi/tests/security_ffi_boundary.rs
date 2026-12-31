//! Tier 5 FFI security boundary integration tests for `oxidize_ffi`.
//!
//! Verifies null/misaligned pointer rejection, length bounds/overflow rejection,
//! `FFI-006` span-overlap rejection across solver, graph, and export/calibrator
//! entrypoints, fast WAV sizing, and bounded CSV escaping.

use core::ffi::c_char;
use oxidize_ffi::{
    OxidizeBatteryFitResult, OxidizeDiagnosticBuffer, OxidizeLossTriangleResult,
    OxidizeMutSliceF64, OxidizeMutSliceUsize, OxidizeSliceF64, OxidizeSliceUsize, OxidizeStatus,
    oxidize_actuarial_mack_chain_ladder_csv, oxidize_audio_synthesize_sine_wav,
    oxidize_battery_calibrate_csv, oxidize_export_escape_csv_field, oxidize_graph_dijkstra_f64,
    oxidize_linalg_lu_solve_f64,
};

fn c_buf_to_str(buf: &[c_char]) -> &str {
    let bytes: &[u8] = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len()) };
    let nul_pos = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    core::str::from_utf8(&bytes[..nul_pos]).unwrap_or("")
}

#[test]
fn security_null_misaligned_and_length_overflow_rejected() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let mut x = [0.0_f64; 2];
    let b = [1.0_f64, 2.0];
    let b_view = OxidizeSliceF64 {
        ptr: b.as_ptr(),
        len: b.len(),
    };
    let x_view = OxidizeMutSliceF64 {
        ptr: x.as_mut_ptr(),
        len: x.len(),
    };

    let null_a = OxidizeSliceF64 {
        ptr: core::ptr::null(),
        len: 4,
    };
    assert_eq!(
        unsafe { oxidize_linalg_lu_solve_f64(null_a, b_view, x_view, 2, &mut diag) },
        OxidizeStatus::NullPointer
    );
    assert_eq!(c_buf_to_str(&diag.code), "FFI-001");

    let unaligned_bytes = [0_u8; 32];
    let unaligned_a = OxidizeSliceF64 {
        ptr: unsafe { unaligned_bytes.as_ptr().add(1).cast::<f64>() },
        len: 4,
    };
    assert_eq!(
        unsafe { oxidize_linalg_lu_solve_f64(unaligned_a, b_view, x_view, 2, &mut diag) },
        OxidizeStatus::MisalignedPointer
    );
    assert_eq!(c_buf_to_str(&diag.code), "FFI-002");

    let overflow_a = OxidizeSliceF64 {
        ptr: b.as_ptr(),
        len: usize::MAX,
    };
    assert_eq!(
        unsafe { oxidize_linalg_lu_solve_f64(overflow_a, b_view, x_view, 2, &mut diag) },
        OxidizeStatus::InvalidDimension
    );
    assert_eq!(c_buf_to_str(&diag.code), "FFI-003");
}

#[test]
fn security_overlap_rejected_across_solvers_and_graph_entrypoints() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let mut a = [2.0_f64, 1.0, 5.0, 3.0];
    let b = [3.0_f64, 8.0];
    let st_lu = unsafe {
        oxidize_linalg_lu_solve_f64(
            OxidizeSliceF64 {
                ptr: a.as_ptr(),
                len: 4,
            },
            OxidizeSliceF64 {
                ptr: b.as_ptr(),
                len: 2,
            },
            OxidizeMutSliceF64 {
                ptr: a.as_mut_ptr(),
                len: 2,
            },
            2,
            &mut diag,
        )
    };
    assert_eq!(st_lu, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-006");

    let row_ptr = [0_usize, 1, 1];
    let col_ind = [1_usize];
    let mut weights = [1.5_f64, 0.0];
    let mut parent = [0_usize; 2];
    let st_graph = unsafe {
        oxidize_graph_dijkstra_f64(
            2,
            OxidizeSliceUsize {
                ptr: row_ptr.as_ptr(),
                len: row_ptr.len(),
            },
            OxidizeSliceUsize {
                ptr: col_ind.as_ptr(),
                len: col_ind.len(),
            },
            OxidizeSliceF64 {
                ptr: weights.as_ptr(),
                len: 1,
            },
            0,
            OxidizeMutSliceF64 {
                ptr: weights.as_mut_ptr(),
                len: 2,
            },
            OxidizeMutSliceUsize {
                ptr: parent.as_mut_ptr(),
                len: 2,
            },
            &mut diag,
        )
    };
    assert_eq!(st_graph, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-006");
}

#[test]
fn security_export_calibrator_overlap_and_diag_aliasing_rejected() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let mut bat_out = OxidizeBatteryFitResult::default();
    let st_bat = unsafe {
        oxidize_battery_calibrate_csv(
            (&raw const bat_out).cast::<c_char>(),
            core::mem::size_of::<OxidizeBatteryFitResult>(),
            60.0,
            &mut bat_out,
            &mut diag,
        )
    };
    assert_eq!(st_bat, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-006");

    let mut tri_out = OxidizeLossTriangleResult::default();
    let st_tri = unsafe {
        oxidize_actuarial_mack_chain_ladder_csv(
            (&raw const tri_out).cast::<c_char>(),
            core::mem::size_of::<OxidizeLossTriangleResult>(),
            &mut tri_out,
            &mut diag,
        )
    };
    assert_eq!(st_tri, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-006");

    let mut buf = [b'a' as c_char; 32];
    let mut written = 0_usize;
    let st_csv = unsafe {
        oxidize_export_escape_csv_field(
            buf.as_ptr(),
            8,
            buf.as_mut_ptr(),
            buf.len(),
            &mut written,
            &mut diag,
        )
    };
    assert_eq!(st_csv, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-006");

    let mut wav_buf = [0_usize; 8];
    let st_wav = unsafe {
        oxidize_audio_synthesize_sine_wav(
            440.0,
            44_100,
            64,
            wav_buf.as_mut_ptr().cast::<u8>(),
            core::mem::size_of_val(&wav_buf),
            wav_buf.as_mut_ptr(),
            &mut diag,
        )
    };
    assert_eq!(st_wav, OxidizeStatus::InvalidParameter);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-006");
}

#[test]
fn security_bounded_csv_input_and_fast_wav_sizing() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let mut written = 0_usize;
    let dummy = [b'x' as c_char; 4];

    let st_huge_csv = unsafe {
        oxidize_export_escape_csv_field(
            dummy.as_ptr(),
            (2 * 1024 * 1024) + 1,
            core::ptr::null_mut(),
            0,
            &mut written,
            &mut diag,
        )
    };
    assert_eq!(st_huge_csv, OxidizeStatus::InvalidDimension);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-003");

    let st_size = unsafe {
        oxidize_audio_synthesize_sine_wav(
            440.0,
            44_100,
            480_000,
            core::ptr::null_mut(),
            0,
            &mut written,
            &mut diag,
        )
    };
    assert_eq!(st_size, OxidizeStatus::BufferTooSmall);
    assert_eq!(c_buf_to_str(&diag.code), "FFI-BUF");
    assert_eq!(written, 44 + 4 * 480_000);
}
