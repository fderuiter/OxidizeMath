//! Headless CSV/JSON table serialization, bounded CSV parsing, WebGPU `@compute` WGSL
//! shader emission, and stereo PCM16 WAV synthesis bindings for `@oxidizemath/wasm`.
// [cite:math_commons]

use crate::error::WasmSdkError;
use crate::error_to_js_value;
use math_commons::ast::shader_foundry_compute::{
    PdeComputeKinetics, PdeStencilComputeSpec, emit_pde_stencil_compute_wgsl,
};
use oxidize_core::audio::{SonificationFrame, VoiceSpec, synthesize_frames_to_wav};
use oxidize_core::export::{
    BoundedDelimitedReader, ExportCell, ExportTable, escape_csv_field, format_tables_csv,
    format_tables_json,
};
use wasm_bindgen::prelude::*;

fn build_numeric_table(
    table_name: &str,
    headers: Vec<String>,
    flat_values: &[f64],
    cols: usize,
) -> Result<ExportTable, WasmSdkError> {
    if cols == 0 || headers.len() != cols || !flat_values.len().is_multiple_of(cols) {
        return Err(WasmSdkError::invalid_argument(
            "EXPORT_INVALID_SHAPE",
            "headers.len() must equal cols > 0 and flat_values.len() must be a multiple of cols",
            cols,
            headers.len(),
        ));
    }
    let rows = flat_values
        .chunks_exact(cols)
        .map(|chunk| chunk.iter().copied().map(ExportCell::Float).collect())
        .collect();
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
) -> Result<String, JsValue> {
    let table = build_numeric_table(table_name, headers, flat_values, cols)
        .map_err(|e| error_to_js_value(&e))?;
    format_tables_csv(&[table]).ok_or_else(|| {
        error_to_js_value(&WasmSdkError::invalid_argument(
            "EXPORT_EMPTY_TABLE",
            "empty table export",
            1,
            0,
        ))
    })
}

/// Formats a flat row-major numeric matrix into a structured JSON table string.
#[wasm_bindgen(js_name = exportTableJson)]
pub fn wasm_export_table_json(
    table_name: &str,
    headers: Vec<String>,
    flat_values: &[f64],
    cols: usize,
) -> Result<String, JsValue> {
    let table = build_numeric_table(table_name, headers, flat_values, cols)
        .map_err(|e| error_to_js_value(&e))?;
    format_tables_json(&[table]).ok_or_else(|| {
        error_to_js_value(&WasmSdkError::invalid_argument(
            "EXPORT_EMPTY_TABLE",
            "empty table export",
            1,
            0,
        ))
    })
}

/// Validates and counts rows in a bounded CSV/TSV payload using [`BoundedDelimitedReader`].
#[wasm_bindgen(js_name = parseBoundedCsvRowCount)]
pub fn wasm_parse_bounded_csv_row_count(payload: &str) -> Result<usize, JsValue> {
    let rows = BoundedDelimitedReader::new()
        .parse_rows(payload)
        .map_err(|e| {
            error_to_js_value(&WasmSdkError::invalid_argument(
                "EXPORT_CSV_PARSE",
                e.to_string(),
                1,
                payload.len(),
            ))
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
) -> Result<String, JsValue> {
    let spec = PdeStencilComputeSpec {
        grid_dims: [nx, ny],
        dt,
        d_u,
        d_v,
        rate_primary: feed,
        rate_secondary: kill,
        kinetics: PdeComputeKinetics::GrayScott,
    };
    emit_pde_stencil_compute_wgsl(&spec).map_err(|e| {
        error_to_js_value(&WasmSdkError::invalid_argument(
            "EXPORT_SHADER_EMIT",
            e.to_string(),
            1,
            0,
        ))
    })
}

/// Synthesizes a deterministic stereo PCM16 RIFF `WAVE` buffer for a pure sine tone.
#[wasm_bindgen(js_name = synthesizeSineWavPcm16)]
#[must_use]
pub fn wasm_synthesize_sine_wav_pcm16(
    freq_hz: f32,
    duration_samples: usize,
    sample_rate: u32,
) -> Vec<u8> {
    let mut frame = SonificationFrame::silent();
    frame.active_voices = 1;
    frame.voices[0] = VoiceSpec {
        freq_hz,
        gain: 0.5,
        pan: 0.0,
        ..VoiceSpec::default()
    };
    synthesize_frames_to_wav(
        &[frame],
        sample_rate.max(8_000),
        duration_samples.clamp(64, 480_000),
        0.5,
    )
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

        let wav = wasm_synthesize_sine_wav_pcm16(440.0, 256, 44_100);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
    }
}
