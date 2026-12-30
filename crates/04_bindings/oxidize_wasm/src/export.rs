//! Headless CSV/JSON table serialization, bounded CSV parsing, WebGPU `@compute` WGSL
//! shader emission, and stereo PCM16 WAV synthesis bindings for `@oxidizemath/wasm`.
// [cite:math_commons]

use crate::error::{WasmSdkError, WasmSdkResult};
use math_commons::ast::shader_foundry_compute::{
    PdeComputeKinetics, PdeStencilComputeSpec, emit_pde_stencil_compute_wgsl,
};
use oxidize_core::audio::{SonificationFrame, VoiceSpec, synthesize_frames_to_wav};
use oxidize_core::export::{
    BoundedDelimitedReader, ExportCell, ExportTable, escape_csv_field, format_tables_csv,
    format_tables_json,
};
use wasm_bindgen::prelude::*;

/// Maximum number of scalar cells permitted in a single WebAssembly numeric table export.
pub const MAX_EXPORT_CELLS: usize = 1_000_000;

fn build_numeric_table(
    table_name: &str,
    headers: Vec<String>,
    flat_values: &[f64],
    cols: usize,
) -> WasmSdkResult<ExportTable> {
    if cols == 0 || headers.len() != cols || !flat_values.len().is_multiple_of(cols) {
        return Err(WasmSdkError::invalid_argument(
            "EXPORT_INVALID_SHAPE",
            "headers.len() must equal cols > 0 and flat_values.len() must be a multiple of cols",
            cols,
            headers.len(),
        ));
    }
    if flat_values.len() > MAX_EXPORT_CELLS {
        return Err(WasmSdkError::invalid_argument(
            "EXPORT_CAPACITY_EXCEEDED",
            format!(
                "table cell count {} exceeds MAX_EXPORT_CELLS ({MAX_EXPORT_CELLS})",
                flat_values.len()
            ),
            MAX_EXPORT_CELLS,
            flat_values.len(),
        ));
    }
    let row_count = flat_values.len() / cols;
    let mut rows = Vec::new();
    rows.try_reserve_exact(row_count).map_err(|_| {
        WasmSdkError::invalid_argument(
            "EXPORT_ALLOC_FAILED",
            "failed to reserve table row buffer in WASM linear memory",
            row_count,
            0,
        )
    })?;
    for chunk in flat_values.chunks_exact(cols) {
        let mut row = Vec::new();
        row.try_reserve_exact(cols).map_err(|_| {
            WasmSdkError::invalid_argument(
                "EXPORT_ALLOC_FAILED",
                "failed to reserve table cell buffer in WASM linear memory",
                cols,
                0,
            )
        })?;
        row.extend(chunk.iter().copied().map(ExportCell::Float));
        rows.push(row);
    }
    Ok(ExportTable {
        name: table_name.to_string(),
        headers,
        rows,
    })
}

/// Escapes a single CSV field per RFC 4180 + CWE-1236 spreadsheet formula-injection neutralization.
#[wasm_bindgen(js_name = escapeCsvField)]
#[must_use]
pub fn wasm_escape_csv_field(field: &str) -> String {
    escape_csv_field(field)
}

/// Formats a flat row-major numeric matrix into a formula-safe CSV table string.
#[wasm_bindgen(js_name = exportTableCsv)]
pub fn wasm_export_table_csv(
    table_name: &str,
    headers: Vec<String>,
    flat_values: &[f64],
    cols: usize,
) -> WasmSdkResult<String> {
    let table = build_numeric_table(table_name, headers, flat_values, cols)?;
    format_tables_csv(&[table]).ok_or_else(|| {
        WasmSdkError::invalid_argument("EXPORT_EMPTY_TABLE", "empty table export", 1, 0)
    })
}

/// Formats a flat row-major numeric matrix into a structured JSON table string.
#[wasm_bindgen(js_name = exportTableJson)]
pub fn wasm_export_table_json(
    table_name: &str,
    headers: Vec<String>,
    flat_values: &[f64],
    cols: usize,
) -> WasmSdkResult<String> {
    let table = build_numeric_table(table_name, headers, flat_values, cols)?;
    format_tables_json(&[table]).ok_or_else(|| {
        WasmSdkError::invalid_argument("EXPORT_EMPTY_TABLE", "empty table export", 1, 0)
    })
}

/// Validates and counts rows in a bounded CSV/TSV payload using [`BoundedDelimitedReader`].
#[wasm_bindgen(js_name = parseBoundedCsvRowCount)]
pub fn wasm_parse_bounded_csv_row_count(payload: &str) -> WasmSdkResult<usize> {
    let rows = BoundedDelimitedReader::new()
        .parse_rows(payload)
        .map_err(|e| {
            WasmSdkError::invalid_argument("EXPORT_CSV_PARSE", e.to_string(), 1, payload.len())
        })?;
    Ok(rows.len())
}

/// Emits a standalone 2D Gray-Scott reaction-diffusion WebGPU `@compute` WGSL kernel.
#[wasm_bindgen(js_name = emitPdeComputeWgsl)]
pub fn wasm_emit_pde_compute_wgsl(
    nx: u32,
    ny: u32,
    dt: f64,
    d_u: f64,
    d_v: f64,
    feed: f64,
    kill: f64,
) -> WasmSdkResult<String> {
    let spec = PdeStencilComputeSpec {
        grid_dims: [nx, ny],
        dt,
        d_u,
        d_v,
        rate_primary: feed,
        rate_secondary: kill,
        kinetics: PdeComputeKinetics::GrayScott,
    };
    emit_pde_stencil_compute_wgsl(&spec)
        .map_err(|e| WasmSdkError::invalid_argument("EXPORT_SHADER_EMIT", e.to_string(), 1, 0))
}

/// Synthesizes a deterministic stereo PCM16 RIFF `WAVE` buffer for a pure sine tone.
#[wasm_bindgen(js_name = synthesizeSineWavPcm16)]
pub fn wasm_synthesize_sine_wav_pcm16(
    freq_hz: f32,
    duration_samples: usize,
    sample_rate: u32,
) -> WasmSdkResult<Vec<u8>> {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return Err(WasmSdkError::invalid_argument(
            "AUD_INVALID_FREQ",
            "freq_hz must be finite and strictly positive",
            1,
            0,
        ));
    }
    let mut frame = SonificationFrame::silent();
    frame.active_voices = 1;
    frame.voices[0] = VoiceSpec {
        freq_hz,
        gain: 0.5,
        pan: 0.0,
        ..VoiceSpec::default()
    };
    Ok(synthesize_frames_to_wav(
        &[frame],
        sample_rate.max(8_000),
        duration_samples.clamp(64, 480_000),
        0.5,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exports_csv_json_wgsl_and_wav_from_wasm_bindings() {
        assert_eq!(wasm_escape_csv_field("=SUM(A1)"), "\"'=SUM(A1)\"");
        let csv = wasm_export_table_csv(
            "demo",
            vec!["x".into(), "y".into()],
            &[0.0, 1.0, 2.0, 4.0],
            2,
        )
        .expect("csv");
        assert!(csv.contains("x,y"));

        let json = wasm_export_table_json("demo", vec!["x".into(), "y".into()], &[0.0, 1.0], 2)
            .expect("json");
        assert!(json.contains("\"x\""));

        assert_eq!(wasm_parse_bounded_csv_row_count("a,b\n1,2\n").unwrap(), 2);

        let wgsl =
            wasm_emit_pde_compute_wgsl(64, 64, 0.01, 0.16, 0.08, 0.035, 0.065).expect("wgsl");
        assert!(wgsl.contains("@compute"));

        let wav = wasm_synthesize_sine_wav_pcm16(440.0, 256, 44_100).expect("wav");
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
    }

    #[test]
    fn wasm_export_error_paths_return_structured_errors_on_native_host() {
        let shape_err = wasm_export_table_csv("bad", vec!["x".into()], &[1.0, 2.0], 0).unwrap_err();
        assert_eq!(shape_err.code, "EXPORT_INVALID_SHAPE");

        let oversized = vec![0.0_f64; MAX_EXPORT_CELLS + 1];
        let cap_err = wasm_export_table_json("big", vec!["x".into()], &oversized, 1).unwrap_err();
        assert_eq!(cap_err.code, "EXPORT_CAPACITY_EXCEEDED");

        let csv_err = wasm_parse_bounded_csv_row_count("\"unterminated").unwrap_err();
        assert_eq!(csv_err.code, "EXPORT_CSV_PARSE");

        let wgsl_err =
            wasm_emit_pde_compute_wgsl(64, 64, f64::NAN, 0.16, 0.08, 0.035, 0.065).unwrap_err();
        assert_eq!(wgsl_err.code, "EXPORT_SHADER_EMIT");

        for bad_freq in [0.0_f32, -440.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let wav_err = wasm_synthesize_sine_wav_pcm16(bad_freq, 128, 44_100).unwrap_err();
            assert_eq!(wav_err.code, "AUD_INVALID_FREQ");
        }
    }
}
