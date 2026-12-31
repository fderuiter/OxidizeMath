use super::*;

#[test]
fn ffi_battery_actuarial_csv_and_wav_roundtrip() {
    let csv = "cycles,soh\n0,1.0\n250,0.94\n500,0.89\n1000,0.82\n1500,0.76\n";
    let mut bat_out = OxidizeBatteryFitResult::default();
    let mut diag = OxidizeDiagnosticBuffer::default();
    let st = unsafe {
        oxidize_battery_calibrate_csv(
            csv.as_ptr().cast::<c_char>(),
            csv.len(),
            60.0,
            &mut bat_out,
            &mut diag,
        )
    };
    assert_eq!(st, OxidizeStatus::Ok);
    assert_eq!(bat_out.row_count, 5);
    assert!(bat_out.fitted_n70_cycles > 500.0);

    let tri_csv = "100,150,180\n120,175\n140\n";
    let mut tri_out = OxidizeLossTriangleResult::default();
    let st_tri = unsafe {
        oxidize_actuarial_mack_chain_ladder_csv(
            tri_csv.as_ptr().cast::<c_char>(),
            tri_csv.len(),
            &mut tri_out,
            &mut diag,
        )
    };
    assert_eq!(st_tri, OxidizeStatus::Ok);
    assert_eq!(tri_out.origin_years, 3);
    assert!(tri_out.total_ultimate > tri_out.total_paid);

    let raw_cell = "=SUM(A1)";
    let mut esc_buf = [0 as c_char; 64];
    let mut esc_len = 0usize;
    let st_esc = unsafe {
        oxidize_export_escape_csv_field(
            raw_cell.as_ptr().cast::<c_char>(),
            raw_cell.len(),
            esc_buf.as_mut_ptr(),
            esc_buf.len(),
            &mut esc_len,
            &mut diag,
        )
    };
    assert_eq!(st_esc, OxidizeStatus::Ok);
    assert!(esc_len > raw_cell.len());

    let mut wav_buf = vec![0u8; 4096];
    let mut wav_len = 0usize;
    let st_wav = unsafe {
        oxidize_audio_synthesize_sine_wav(
            440.0,
            44_100,
            128,
            wav_buf.as_mut_ptr(),
            wav_buf.len(),
            &mut wav_len,
            &mut diag,
        )
    };
    assert_eq!(st_wav, OxidizeStatus::Ok);
    assert_eq!(&wav_buf[0..4], b"RIFF");
    assert_eq!(&wav_buf[8..12], b"WAVE");
}

#[test]
fn ffi_clears_stale_diagnostics_and_allows_empty_csv_field() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let mut esc_len = 99usize;
    let err_st = unsafe {
        oxidize_audio_synthesize_sine_wav(
            -1.0,
            44_100,
            128,
            core::ptr::null_mut(),
            0,
            &mut esc_len,
            &mut diag,
        )
    };
    assert_eq!(err_st, OxidizeStatus::InvalidParameter);
    assert_eq!(diag.status, OxidizeStatus::InvalidParameter);

    let ok_empty = unsafe {
        oxidize_export_escape_csv_field(
            core::ptr::null(),
            0,
            core::ptr::null_mut(),
            0,
            &mut esc_len,
            &mut diag,
        )
    };
    assert_eq!(ok_empty, OxidizeStatus::Ok);
    assert_eq!(esc_len, 0);
    assert_eq!(diag.status, OxidizeStatus::Ok);
    assert_eq!(diag.message[0], 0);

    let _ = unsafe {
        oxidize_audio_synthesize_sine_wav(
            f32::NAN,
            44_100,
            128,
            core::ptr::null_mut(),
            0,
            &mut esc_len,
            &mut diag,
        )
    };
    assert_eq!(diag.status, OxidizeStatus::InvalidParameter);

    let mut wav_buf = vec![0u8; 4096];
    let ok_wav = unsafe {
        oxidize_audio_synthesize_sine_wav(
            440.0,
            44_100,
            128,
            wav_buf.as_mut_ptr(),
            wav_buf.len(),
            &mut esc_len,
            &mut diag,
        )
    };
    assert_eq!(ok_wav, OxidizeStatus::Ok);
    assert_eq!(diag.status, OxidizeStatus::Ok);
    assert_eq!(diag.message[0], 0);
}

fn diag_code_str(diag: &OxidizeDiagnosticBuffer) -> &str {
    let bytes =
        unsafe { core::slice::from_raw_parts(diag.code.as_ptr().cast::<u8>(), diag.code.len()) };
    let nul = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    core::str::from_utf8(&bytes[..nul]).unwrap_or("")
}

#[test]
fn ffi_rejects_overlapping_spans_across_all_four_export_calibrators() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let mut bat = OxidizeBatteryFitResult::default();
    let st1 = unsafe {
        oxidize_battery_calibrate_csv(
            (&raw const bat).cast::<c_char>(),
            core::mem::size_of::<OxidizeBatteryFitResult>(),
            60.0,
            &mut bat,
            &mut diag,
        )
    };
    assert_eq!(st1, OxidizeStatus::InvalidParameter);
    assert_eq!(diag_code_str(&diag), "FFI-006");

    let mut tri = OxidizeLossTriangleResult::default();
    let st2 = unsafe {
        oxidize_actuarial_mack_chain_ladder_csv(
            (&raw const diag).cast::<c_char>(),
            16,
            &mut tri,
            &mut diag,
        )
    };
    assert_eq!(st2, OxidizeStatus::InvalidParameter);
    assert_eq!(diag_code_str(&diag), "FFI-006");

    let mut buf = [b'a' as c_char; 32];
    let mut written = 0usize;
    let st3 = unsafe {
        oxidize_export_escape_csv_field(
            buf.as_ptr(),
            8,
            buf.as_mut_ptr(),
            buf.len(),
            &mut written,
            &mut diag,
        )
    };
    assert_eq!(st3, OxidizeStatus::InvalidParameter);
    assert_eq!(diag_code_str(&diag), "FFI-006");

    let mut wav = [0usize; 8];
    let st4 = unsafe {
        oxidize_audio_synthesize_sine_wav(
            440.0,
            44_100,
            64,
            wav.as_mut_ptr().cast::<u8>(),
            core::mem::size_of_val(&wav),
            wav.as_mut_ptr(),
            &mut diag,
        )
    };
    assert_eq!(st4, OxidizeStatus::InvalidParameter);
    assert_eq!(diag_code_str(&diag), "FFI-006");
}

#[test]
fn ffi_fast_wav_sizing_and_bounded_csv_escape_length() {
    let mut diag = OxidizeDiagnosticBuffer::default();
    let mut written = 0usize;
    let st_null = unsafe {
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
    assert_eq!(st_null, OxidizeStatus::BufferTooSmall);
    assert_eq!(written, WAV_HEADER_BYTES + 4 * 480_000);

    let mut small = [0u8; 16];
    let st_small = unsafe {
        oxidize_audio_synthesize_sine_wav(
            440.0,
            44_100,
            10,
            small.as_mut_ptr(),
            small.len(),
            &mut written,
            &mut diag,
        )
    };
    assert_eq!(st_small, OxidizeStatus::BufferTooSmall);
    assert_eq!(written, WAV_HEADER_BYTES + 4 * MIN_WAV_SAMPLES);

    let dummy = [b'x' as c_char; 4];
    let st_big = unsafe {
        oxidize_export_escape_csv_field(
            dummy.as_ptr(),
            MAX_CSV_FIELD_BYTES + 1,
            core::ptr::null_mut(),
            0,
            &mut written,
            &mut diag,
        )
    };
    assert_eq!(st_big, OxidizeStatus::InvalidDimension);
    assert_eq!(diag_code_str(&diag), "FFI-003");
}
