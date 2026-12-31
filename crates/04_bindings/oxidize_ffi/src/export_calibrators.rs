//! C99/C++ ABI entrypoints for promoted empirical calibrators and headless export utilities.
// [cite:battery_degradation]
// [cite:actuarial_mathematics]

use crate::ffi_safety::{
    MemorySpan, SliceLengthPolicy, catch_ffi_panic, check_spans_disjoint, raw_const_slice,
    raw_mut_slice, validate_out_ptr_meta, validate_raw_slice_meta, write_boundary_err,
};
use crate::types::{
    OxidizeBatteryFitResult, OxidizeDiagnosticBuffer, OxidizeLossTriangleResult, OxidizeStatus,
};
use core::ffi::c_char;
use oxidizemath::audio::{
    SonificationFrame, VoiceSpec, WAV_HEADER_BYTES, synthesize_frames_to_wav,
};
use oxidizemath::engineering::battery_degradation::{
    ChemistryPreset, DepthOfDischarge, ElectrochemicalAgingModel, io as bat_io,
};
use oxidizemath::export::{DEFAULT_MAX_BYTES, escape_csv_field};

const MAX_CSV_FIELD_BYTES: usize = DEFAULT_MAX_BYTES;
const MIN_WAV_SAMPLES: usize = 64;
const MAX_WAV_SAMPLES: usize = 480_000;

unsafe fn validate_utf8_and_out_ptr<'a, T>(
    ptr: *const c_char,
    len: usize,
    result_out: *mut T,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<(&'a str, &'a mut T), OxidizeStatus> {
    let raw_ptr = ptr.cast::<u8>();
    validate_raw_slice_meta(raw_ptr, len, SliceLengthPolicy::NonEmpty, false, diag_out)?;
    validate_out_ptr_meta(result_out, diag_out)?;
    let inputs = [MemorySpan::from_slice(raw_ptr, len, false, diag_out)?];
    let outputs = [MemorySpan::from_ptr(result_out.cast_const())];
    unsafe { check_spans_disjoint(&inputs, &outputs, diag_out) }?;
    // SAFETY: Validated non-null, aligned, within address bounds, and disjoint from outputs/diag_out.
    let raw = unsafe { raw_const_slice(raw_ptr, len) };
    let text = core::str::from_utf8(raw).map_err(|_| unsafe {
        write_boundary_err(
            diag_out,
            OxidizeStatus::InvalidParameter,
            "FFI-UTF8",
            "input byte buffer is not valid UTF-8",
        )
    })?;
    // SAFETY: `result_out` is validated non-null, aligned, and disjoint from input and `diag_out`.
    Ok((text, unsafe { &mut *result_out }))
}

fn optional_out_buf_span(
    out_buf: *mut u8,
    out_cap: usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<MemorySpan, OxidizeStatus> {
    if out_buf.is_null() {
        return Ok(MemorySpan::from_ptr(core::ptr::null::<u8>()));
    }
    validate_raw_slice_meta(
        out_buf.cast_const(),
        out_cap,
        SliceLengthPolicy::AllowEmpty,
        true,
        diag_out,
    )?;
    MemorySpan::from_slice(out_buf.cast_const(), out_cap, true, diag_out)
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
    unsafe {
        catch_ffi_panic(diag_out, || {
            let (csv, out) = match validate_utf8_and_out_ptr(csv_ptr, csv_len, result_out, diag_out)
            {
                Ok(pair) => pair,
                Err(status) => return status,
            };
            if !dod_percent.is_finite() {
                return write_boundary_err(
                    diag_out,
                    OxidizeStatus::NonFiniteInput,
                    "FFI-NAN",
                    "dod_percent must be finite",
                );
            }
            let rows = match bat_io::parse_calibration_csv(csv) {
                Ok(r) => r,
                Err(e) => {
                    return write_boundary_err(
                        diag_out,
                        OxidizeStatus::InvalidParameter,
                        "BAT-CSV",
                        &e.to_string(),
                    );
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
                    crate::solvers::oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(e) => write_boundary_err(
                    diag_out,
                    OxidizeStatus::ConvergenceFailure,
                    "BAT-FIT",
                    &e.to_string(),
                ),
            }
        })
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
    unsafe {
        catch_ffi_panic(diag_out, || {
            let (payload, out) =
                match validate_utf8_and_out_ptr(payload_ptr, payload_len, result_out, diag_out) {
                    Ok(pair) => pair,
                    Err(status) => return status,
                };
            let tri = match oxidizemath::actuarial::io::parse_loss_triangle_payload(
                "claims.csv",
                payload,
            ) {
                Ok(t) => t,
                Err(e) => {
                    return write_boundary_err(
                        diag_out,
                        OxidizeStatus::InvalidParameter,
                        "ACT-TRI",
                        &e.to_string(),
                    );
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
                    crate::solvers::oxidize_diagnostic_clear(diag_out);
                    OxidizeStatus::Ok
                }
                Err(e) => write_boundary_err(
                    diag_out,
                    OxidizeStatus::InvalidParameter,
                    "ACT-MACK",
                    &e.to_string(),
                ),
            }
        })
    }
}

unsafe fn validate_escape_csv_spans(
    input_ptr: *const c_char,
    input_len: usize,
    out_buf: *mut c_char,
    out_cap: usize,
    out_written: *mut usize,
    diag_out: *mut OxidizeDiagnosticBuffer,
) -> Result<(), OxidizeStatus> {
    validate_out_ptr_meta(out_written, diag_out)?;
    if input_len > MAX_CSV_FIELD_BYTES {
        return Err(unsafe {
            write_boundary_err(
                diag_out,
                OxidizeStatus::InvalidDimension,
                "FFI-003",
                "input CSV field exceeds maximum allowed byte length",
            )
        });
    }
    let raw_in_ptr = input_ptr.cast::<u8>();
    validate_raw_slice_meta(
        raw_in_ptr,
        input_len,
        SliceLengthPolicy::AllowEmpty,
        false,
        diag_out,
    )?;
    let in_span = MemorySpan::from_slice(raw_in_ptr, input_len, false, diag_out)?;
    let out_buf_span = optional_out_buf_span(out_buf.cast::<u8>(), out_cap, diag_out)?;
    let written_span = MemorySpan::from_ptr(out_written.cast_const());
    unsafe { check_spans_disjoint(&[in_span], &[out_buf_span, written_span], diag_out) }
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
    unsafe {
        catch_ffi_panic(diag_out, || {
            if let Err(status) = validate_escape_csv_spans(
                input_ptr,
                input_len,
                out_buf,
                out_cap,
                out_written,
                diag_out,
            ) {
                return status;
            }
            let written = &mut *out_written;
            if input_len == 0 {
                *written = 0;
                crate::solvers::oxidize_diagnostic_clear(diag_out);
                return OxidizeStatus::Ok;
            }
            let raw = raw_const_slice(input_ptr.cast::<u8>(), input_len);
            let Ok(input) = core::str::from_utf8(raw) else {
                return write_boundary_err(
                    diag_out,
                    OxidizeStatus::InvalidParameter,
                    "FFI-UTF8",
                    "input byte buffer is not valid UTF-8",
                );
            };
            let escaped = escape_csv_field(input);
            let bytes = escaped.as_bytes();
            *written = bytes.len();
            if out_buf.is_null() || out_cap < bytes.len() {
                return write_boundary_err(
                    diag_out,
                    OxidizeStatus::BufferTooSmall,
                    "FFI-BUF",
                    "output buffer too small for escaped CSV field",
                );
            }
            raw_mut_slice(out_buf.cast::<u8>(), bytes.len()).copy_from_slice(bytes);
            crate::solvers::oxidize_diagnostic_clear(diag_out);
            OxidizeStatus::Ok
        })
    }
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
    unsafe {
        catch_ffi_panic(diag_out, || {
            if let Err(status) = validate_out_ptr_meta(out_written, diag_out) {
                return status;
            }
            let out_buf_span = match optional_out_buf_span(out_buf, out_cap, diag_out) {
                Ok(s) => s,
                Err(status) => return status,
            };
            let written_span = MemorySpan::from_ptr(out_written.cast_const());
            if let Err(status) = check_spans_disjoint(&[], &[out_buf_span, written_span], diag_out)
            {
                return status;
            }
            let written = &mut *out_written;
            if !freq_hz.is_finite() || freq_hz <= 0.0 {
                return write_boundary_err(
                    diag_out,
                    OxidizeStatus::InvalidParameter,
                    "AUD-FREQ",
                    "freq_hz must be finite and positive",
                );
            }
            let clamped_samples = duration_samples.clamp(MIN_WAV_SAMPLES, MAX_WAV_SAMPLES);
            let required_bytes = WAV_HEADER_BYTES + 4 * clamped_samples;
            *written = required_bytes;
            if out_buf.is_null() || out_cap < required_bytes {
                return write_boundary_err(
                    diag_out,
                    OxidizeStatus::BufferTooSmall,
                    "FFI-BUF",
                    "output buffer too small for WAV payload",
                );
            }
            let mut frame = SonificationFrame::silent();
            frame.active_voices = 1;
            frame.voices[0] = VoiceSpec {
                freq_hz,
                gain: 0.5,
                pan: 0.0,
                ..VoiceSpec::default()
            };
            let wav =
                synthesize_frames_to_wav(&[frame], sample_rate.max(8_000), clamped_samples, 0.5);
            *written = wav.len();
            let dst = raw_mut_slice(out_buf, wav.len());
            dst.copy_from_slice(&wav);
            crate::solvers::oxidize_diagnostic_clear(diag_out);
            OxidizeStatus::Ok
        })
    }
}

#[cfg(test)]
mod tests;
