//! C99/C++ ABI entrypoints for promoted empirical calibrators and headless export utilities.
// [cite:battery_degradation]
// [cite:actuarial_mathematics]

use crate::ffi_safety::{validate_const_slice, validate_out_ptr, write_boundary_err};
use crate::types::{
    OxidizeBatteryFitResult, OxidizeDiagnosticBuffer, OxidizeLossTriangleResult, OxidizeStatus,
};
use core::ffi::c_char;
use core::slice;
use oxidizemath::audio::{SonificationFrame, VoiceSpec, synthesize_frames_to_wav};
use oxidizemath::engineering::battery_degradation::{
    ChemistryPreset, DepthOfDischarge, ElectrochemicalAgingModel, io as bat_io,
};
use oxidizemath::export::escape_csv_field;

unsafe fn read_utf8_arg<'a>(
    ptr: *const c_char,
    len: usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<&'a str, OxidizeStatus> {
    let raw = unsafe { validate_const_slice(ptr.cast::<u8>(), len, "utf8_input", diag_out) }?;
    core::str::from_utf8(raw).map_err(|_| unsafe {
        write_boundary_err(
            diag_out,
            OxidizeStatus::InvalidParameter,
            "FFI-UTF8",
            "input byte buffer is not valid UTF-8",
        )
    })
}

/// Parses an empirical battery capacity-fade CSV payload and fits the NMC811 aging model.
///
/// # Safety
/// `csv_ptr` must reference `csv_len` readable UTF-8 bytes, `result_out` must point to a valid
/// writable `OxidizeBatteryFitResult`, and `diag_out` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_battery_calibrate_csv(
    csv_ptr: *const c_char,
    csv_len: usize,
    dod_percent: f64,
    result_out: *mut OxidizeBatteryFitResult,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let csv = match unsafe { read_utf8_arg(csv_ptr, csv_len, diag_out) } {
        Ok(s) => s,
        Err(status) => return status,
    };
    let out = match unsafe { validate_out_ptr(result_out, diag_out) } {
        Ok(p) => p,
        Err(status) => return status,
    };
    if !dod_percent.is_finite() {
        return unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::NonFiniteInput,
                "FFI-NAN",
                "dod_percent must be finite",
            )
        };
    }
    let rows = match bat_io::parse_calibration_csv(csv) {
        Ok(r) => r,
        Err(e) => {
            return unsafe {
                write_boundary_err(
                    diag_out,
                    OxidizeStatus::InvalidParameter,
                    "BAT-CSV",
                    &e.to_string(),
                )
            };
        }
    };
    let model = ElectrochemicalAgingModel::from_preset(ChemistryPreset::Nmc811);
    match model.calibrate_from_cycles(&rows, DepthOfDischarge::new_clamped(dod_percent)) {
        Ok(fit) => {
            *out = OxidizeBatteryFitResult {
                row_count: rows.len(),
                fitted_n70_cycles: fit.fitted_n70_cycles,
                fitted_exponent_z: fit.fitted_exponent_z,
                rmse: fit.rmse,
            };
            unsafe { crate::solvers::oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(e) => unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::ConvergenceFailure,
                "BAT-FIT",
                &e.to_string(),
            )
        },
    }
}

/// Parses a cumulative loss triangle CSV/JSON payload and computes Mack Chain-Ladder reserves.
///
/// # Safety
/// `payload_ptr` must reference `payload_len` readable UTF-8 bytes, `result_out` must point to a
/// valid writable `OxidizeLossTriangleResult`, and `diag_out` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_actuarial_mack_chain_ladder_csv(
    payload_ptr: *const c_char,
    payload_len: usize,
    result_out: *mut OxidizeLossTriangleResult,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let payload = match unsafe { read_utf8_arg(payload_ptr, payload_len, diag_out) } {
        Ok(s) => s,
        Err(status) => return status,
    };
    let out = match unsafe { validate_out_ptr(result_out, diag_out) } {
        Ok(p) => p,
        Err(status) => return status,
    };
    let tri = match oxidizemath::actuarial::io::parse_loss_triangle_payload("claims.csv", payload) {
        Ok(t) => t,
        Err(e) => {
            return unsafe {
                write_boundary_err(
                    diag_out,
                    OxidizeStatus::InvalidParameter,
                    "ACT-TRI",
                    &e.to_string(),
                )
            };
        }
    };
    match oxidizemath::actuarial::reserving::mack_chain_ladder(&tri) {
        Ok(mack) => {
            *out = OxidizeLossTriangleResult {
                origin_years: tri.size,
                total_paid: mack.total_paid,
                total_ibnr: mack.total_ibnr,
                total_ultimate: mack.total_ultimate,
            };
            unsafe { crate::solvers::oxidize_diagnostic_clear(diag_out) };
            OxidizeStatus::Ok
        }
        Err(e) => unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::InvalidParameter,
                "ACT-MACK",
                &e.to_string(),
            )
        },
    }
}

/// Escapes a CSV field per RFC 4180 + CWE-1236 into a caller-provided UTF-8 buffer.
///
/// # Safety
/// `input_ptr` must reference `input_len` readable bytes; if `out_buf` is non-null it must have
/// capacity `out_cap`; `out_written` must be writable; `diag_out` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_export_escape_csv_field(
    input_ptr: *const c_char,
    input_len: usize,
    out_buf: *mut c_char,
    out_cap: usize,
    out_written: *mut usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let written = match unsafe { validate_out_ptr(out_written, diag_out) } {
        Ok(w) => w,
        Err(status) => return status,
    };
    if input_len == 0 {
        *written = 0;
        unsafe { crate::solvers::oxidize_diagnostic_clear(diag_out) };
        return OxidizeStatus::Ok;
    }
    let input = match unsafe { read_utf8_arg(input_ptr, input_len, diag_out) } {
        Ok(s) => s,
        Err(status) => return status,
    };
    let escaped = escape_csv_field(input);
    let bytes = escaped.as_bytes();
    *written = bytes.len();
    if out_buf.is_null() || out_cap < bytes.len() {
        return unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::BufferTooSmall,
                "FFI-BUF",
                "output buffer too small for escaped CSV field",
            )
        };
    }
    // SAFETY: `out_buf` is non-null with capacity `>= bytes.len()` per caller contract.
    let dst = unsafe { slice::from_raw_parts_mut(out_buf.cast::<u8>(), bytes.len()) };
    dst.copy_from_slice(bytes);
    unsafe { crate::solvers::oxidize_diagnostic_clear(diag_out) };
    OxidizeStatus::Ok
}

/// Synthesizes a deterministic stereo PCM16 RIFF `WAVE` sine tone into a caller-provided buffer.
///
/// # Safety
/// If `out_buf` is non-null it must have capacity `out_cap`; `out_written` must be writable;
/// `diag_out` must be null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oxidize_audio_synthesize_sine_wav(
    freq_hz: f32,
    sample_rate: u32,
    duration_samples: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_written: *mut usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> OxidizeStatus {
    let written = match unsafe { validate_out_ptr(out_written, diag_out) } {
        Ok(w) => w,
        Err(status) => return status,
    };
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::InvalidParameter,
                "AUD-FREQ",
                "freq_hz must be finite and positive",
            )
        };
    }
    let mut frame = SonificationFrame::silent();
    frame.active_voices = 1;
    frame.voices[0] = VoiceSpec {
        freq_hz,
        gain: 0.5,
        pan: 0.0,
        ..VoiceSpec::default()
    };
    let wav = synthesize_frames_to_wav(
        &[frame],
        sample_rate.max(8_000),
        duration_samples.clamp(64, 480_000),
        0.5,
    );
    *written = wav.len();
    if out_buf.is_null() || out_cap < wav.len() {
        return unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::BufferTooSmall,
                "FFI-BUF",
                "output buffer too small for WAV payload",
            )
        };
    }
    // SAFETY: `out_buf` is non-null with capacity `>= wav.len()` per caller contract.
    let dst = unsafe { slice::from_raw_parts_mut(out_buf, wav.len()) };
    dst.copy_from_slice(&wav);
    unsafe { crate::solvers::oxidize_diagnostic_clear(diag_out) };
    OxidizeStatus::Ok
}

#[cfg(test)]
mod tests {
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
        // Trigger a diagnostic error first (negative frequency).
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

        // Empty CSV field succeeds and clears stale diagnostic buffer.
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

        // Re-dirty diagnostic, then verify WAV success clears it too.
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
}
