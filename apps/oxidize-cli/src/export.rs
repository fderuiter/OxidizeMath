//! Headless artifact export subcommand (`oxidize-cli export`) for CSV/JSON tables,
//! WGSL shaders, stereo PCM16 WAV audio, actuarial audit reports, and win-ratio waterfalls.

use crate::cli::{OutputFormat, resolve_export_format};
use crate::io::{MAX_INPUT_BYTES, read_bounded_payload, write_output};
use oxidizemath::ast::shader_foundry::{
    ShaderUniformDefaults, emit_domain_coloring_shader, emit_fractal_shader,
};
use oxidizemath::ast::shader_foundry_compute::{
    PdeComputeKinetics, PdeStencilComputeSpec, emit_pde_stencil_compute_wgsl,
};
use oxidizemath::ast::shader_preludes::ShaderTarget;
use oxidizemath::audio::{
    DEFAULT_WAV_SAMPLE_RATE, SonificationFrame, VoiceSpec, synthesize_frames_to_wav,
};
use oxidizemath::export::{ExportCell, ExportTable, format_tables_csv, format_tables_json};
use oxidizemath::math_commons::math_kernel::colormap::ShaderPalette;
use serde_json::{Value, json};
use std::fs;
use std::path::Path;

fn read_optional_input(path: Option<&Path>) -> Result<Option<String>, String> {
    let Some(p) = path else {
        return Ok(None);
    };
    if p == Path::new("-") {
        return read_bounded_payload(std::io::stdin().lock(), MAX_INPUT_BYTES).map(Some);
    }
    let meta = fs::metadata(p).map_err(|e| format!("Failed to stat `{}`: {e}", p.display()))?;
    if meta.len() as usize > MAX_INPUT_BYTES {
        return Err(format!(
            "Input `{}` exceeds {MAX_INPUT_BYTES} byte safety cap",
            p.display()
        ));
    }
    fs::read_to_string(p)
        .map(Some)
        .map_err(|e| format!("Failed to read `{}`: {e}", p.display()))
}

fn default_shader_uniforms() -> ShaderUniformDefaults {
    ShaderUniformDefaults {
        resolution: [1280, 720],
        viewport: [-2.0, -1.5, 1.0, 1.5],
        max_iter: 256,
        julia_c: [-0.8, 0.156],
        palette: ShaderPalette::default(),
        high_contrast: false,
        smooth_coloring: true,
    }
}

/// Runs a promoted headless exporter and writes the artifact to `--output` or stdout.
pub(crate) fn handle_export(
    kind: &str,
    input: Option<&Path>,
    output: Option<&Path>,
    format: Option<OutputFormat>,
) -> Result<(), String> {
    let resolved = resolve_export_format(kind, format)?;
    if kind == "shader-pde-compute" && input.is_some() {
        return Err(
            "Export kind `shader-pde-compute` does not accept `--input` (uses fixed Gray-Scott stencil parameters)"
                .to_string(),
        );
    }
    let raw = read_optional_input(input)?;
    if kind == "wav-sine" {
        return export_wav_sine(raw.as_deref(), output);
    }
    let text = render_text_export(kind, raw.as_deref(), resolved)?;
    write_output(output, &text)
}

pub(crate) fn render_text_export(
    kind: &str,
    raw: Option<&str>,
    format: OutputFormat,
) -> Result<String, String> {
    let resolved = resolve_export_format(kind, Some(format))?;
    match kind {
        "table" => export_table(raw, resolved),
        "shader-domain-coloring" => export_domain_coloring_shader(raw),
        "shader-fractal" => export_fractal_shader(raw),
        "shader-pde-compute" => {
            if raw.is_some() {
                return Err(
                    "Export kind `shader-pde-compute` does not accept `--input` (uses fixed Gray-Scott stencil parameters)"
                        .to_string(),
                );
            }
            export_pde_compute_shader()
        }
        "actuarial-audit" => export_actuarial_audit(raw, resolved),
        "waterfall" => export_waterfall(raw, resolved),
        other => Err(format!(
            "Export kind `{other}` is not a text exporter (use `handle_export`)"
        )),
    }
}

fn parse_table_headers(obj: &serde_json::Map<String, Value>) -> Result<Vec<String>, String> {
    let raw_headers = obj
        .get("headers")
        .and_then(Value::as_array)
        .ok_or_else(|| "Table JSON missing `headers` array".to_string())?;
    if raw_headers.is_empty() {
        return Err("Table JSON `headers` array cannot be empty".to_string());
    }
    raw_headers
        .iter()
        .enumerate()
        .map(|(idx, h)| {
            h.as_str()
                .map(str::to_string)
                .ok_or_else(|| format!("Table JSON header at index {idx} must be a string"))
        })
        .collect()
}

fn parse_table_cell(cell: &Value, row_idx: usize, col_idx: usize) -> Result<ExportCell, String> {
    match cell {
        Value::Number(n) => {
            let f = n.as_f64().filter(|v| v.is_finite()).ok_or_else(|| {
                format!("Table JSON cell [{row_idx}][{col_idx}] must be a finite number")
            })?;
            Ok(ExportCell::Float(f))
        }
        Value::String(s) => Ok(ExportCell::Text(s.clone())),
        Value::Bool(b) => Ok(ExportCell::Text(b.to_string())),
        _ => Err(format!(
            "Table JSON cell [{row_idx}][{col_idx}] must be a finite number, string, or boolean"
        )),
    }
}

fn parse_table_rows(
    obj: &serde_json::Map<String, Value>,
    expected_cols: usize,
) -> Result<Vec<Vec<ExportCell>>, String> {
    let raw_rows = obj
        .get("rows")
        .and_then(Value::as_array)
        .ok_or_else(|| "Table JSON missing `rows` array".to_string())?;
    raw_rows
        .iter()
        .enumerate()
        .map(|(row_idx, row)| {
            let cells = row
                .as_array()
                .ok_or_else(|| format!("Table JSON row {row_idx} must be an array"))?;
            if cells.len() != expected_cols {
                return Err(format!(
                    "Table JSON row {row_idx} has {} cells, expected {expected_cols} to match headers",
                    cells.len()
                ));
            }
            cells
                .iter()
                .enumerate()
                .map(|(col_idx, cell)| parse_table_cell(cell, row_idx, col_idx))
                .collect()
        })
        .collect()
}

fn export_table(raw: Option<&str>, format: OutputFormat) -> Result<String, String> {
    let payload = raw
        .unwrap_or(r#"{"name":"sample","headers":["x","y"],"rows":[[0.0,1.0],[1.0,2.718281828]]}"#);
    let val: Value =
        serde_json::from_str(payload).map_err(|e| format!("Invalid table JSON input: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "Table JSON input must be a JSON object".to_string())?;
    let name = match obj.get("name") {
        Some(v) => v
            .as_str()
            .ok_or_else(|| "Table JSON `name` field must be a string".to_string())?
            .to_string(),
        None => "table".to_string(),
    };
    let headers = parse_table_headers(obj)?;
    let rows = parse_table_rows(obj, headers.len())?;
    let table = ExportTable {
        name,
        headers,
        rows,
    };
    match format {
        OutputFormat::Json => format_tables_json(&[table])
            .ok_or_else(|| "Table export produced empty JSON".to_string()),
        OutputFormat::Csv => {
            format_tables_csv(&[table]).ok_or_else(|| "Table export produced empty CSV".to_string())
        }
        other => Err(format!(
            "Export kind `table` only supports `--format csv` or `--format json` (got {other:?})"
        )),
    }
}

fn export_domain_coloring_shader(raw: Option<&str>) -> Result<String, String> {
    let expr_str = raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("z^2 + c");
    let expr = oxidizemath::ast::parser::parse(expr_str)
        .map_err(|e| format!("Failed to parse expression `{expr_str}`: {e}"))?;
    emit_domain_coloring_shader(ShaderTarget::Wgsl, &expr, &default_shader_uniforms())
        .map_err(|e| e.to_string())
}

fn export_fractal_shader(raw: Option<&str>) -> Result<String, String> {
    let expr_str = raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("z^2 + c");
    let expr = oxidizemath::ast::parser::parse(expr_str)
        .map_err(|e| format!("Failed to parse expression `{expr_str}`: {e}"))?;
    emit_fractal_shader(ShaderTarget::Wgsl, &expr, false, &default_shader_uniforms())
        .map_err(|e| e.to_string())
}

fn export_pde_compute_shader() -> Result<String, String> {
    let spec = PdeStencilComputeSpec {
        grid_dims: [128, 128],
        dt: 0.01,
        d_u: 0.16,
        d_v: 0.08,
        rate_primary: 0.035,
        rate_secondary: 0.065,
        kinetics: PdeComputeKinetics::GrayScott,
    };
    emit_pde_stencil_compute_wgsl(&spec).map_err(|e| e.to_string())
}

fn parse_wav_sine_freq(raw: Option<&str>) -> Result<f32, String> {
    let Some(text) = raw else {
        return Ok(440.0);
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("Frequency input for `wav-sine` cannot be empty".to_string());
    }
    let freq = trimmed
        .parse::<f32>()
        .map_err(|e| format!("Invalid frequency `{trimmed}` for `wav-sine`: {e}"))?;
    if !freq.is_finite() || freq <= 0.0 {
        return Err(format!(
            "Frequency for `wav-sine` must be finite and strictly positive (got {freq})"
        ));
    }
    Ok(freq)
}

fn export_wav_sine(raw: Option<&str>, output: Option<&Path>) -> Result<(), String> {
    let freq_hz = parse_wav_sine_freq(raw)?;
    let mut frame = SonificationFrame::silent();
    frame.active_voices = 1;
    frame.voices[0] = VoiceSpec {
        freq_hz,
        gain: 0.5,
        pan: 0.0,
        ..VoiceSpec::default()
    };
    let wav = synthesize_frames_to_wav(&[frame], DEFAULT_WAV_SAMPLE_RATE, 22_050, 0.5);
    if let Some(dest) = output {
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed creating output dir `{}`: {e}", parent.display()))?;
        }
        fs::write(dest, &wav)
            .map_err(|e| format!("Failed writing WAV `{}`: {e}", dest.display()))?;
    } else {
        let meta = json!({
            "kind": "wav-sine",
            "freq_hz": freq_hz,
            "sample_rate": DEFAULT_WAV_SAMPLE_RATE,
            "bytes": wav.len(),
            "riff_magic": String::from_utf8_lossy(&wav[0..4]),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&meta).unwrap_or_else(|_| "{}".to_string())
        );
    }
    Ok(())
}

#[cfg(feature = "actuarial")]
fn format_reserving_audit_csv(total_paid: f64, total_ibnr: f64, total_ultimate: f64) -> String {
    let mut out = String::from("domain,metric,value\n");
    let rows = [
        (
            "Reserving",
            "Mack Chain-Ladder Paid ($)",
            format!("{total_paid:.2}"),
        ),
        (
            "Reserving",
            "Mack Chain-Ladder IBNR ($)",
            format!("{total_ibnr:.2}"),
        ),
        (
            "Reserving",
            "Mack Chain-Ladder Ultimate ($)",
            format!("{total_ultimate:.2}"),
        ),
    ];
    for (dom, metric, val) in rows {
        out.push_str(&format!(
            "{},{},{val}\n",
            oxidizemath::export::escape_csv_field(dom),
            oxidizemath::export::escape_csv_field(metric),
        ));
    }
    out.push_str("# view=ChainLadderCli\n");
    out
}

#[cfg(feature = "actuarial")]
fn format_reserving_audit_json(
    total_paid: f64,
    total_ibnr: f64,
    total_ultimate: f64,
) -> Result<String, String> {
    let report = json!({
        "schema_version": "1.0",
        "domain": "actuarial",
        "scope": "reserving",
        "state": { "source": "cli" },
        "summary": {
            "total_paid": total_paid,
            "total_ibnr": total_ibnr,
            "total_ultimate": total_ultimate,
        }
    });
    let mut text = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("Failed serializing actuarial audit JSON: {e}"))?;
    text.push('\n');
    Ok(text)
}

#[cfg(feature = "actuarial")]
fn export_actuarial_audit(raw: Option<&str>, format: OutputFormat) -> Result<String, String> {
    let csv_tri = raw.unwrap_or("100,150,180\n120,175\n140\n");
    let tri = oxidizemath::actuarial::io::parse_loss_triangle_payload("claims.csv", csv_tri)
        .map_err(|e| e.to_string())?;
    let mack =
        oxidizemath::actuarial::reserving::mack_chain_ladder(&tri).map_err(|e| e.to_string())?;
    match format {
        OutputFormat::Json => {
            format_reserving_audit_json(mack.total_paid, mack.total_ibnr, mack.total_ultimate)
        }
        OutputFormat::Csv => Ok(format_reserving_audit_csv(
            mack.total_paid,
            mack.total_ibnr,
            mack.total_ultimate,
        )),
        other => Err(format!(
            "Export kind `actuarial-audit` only supports `--format csv` or `--format json` (got {other:?})"
        )),
    }
}

#[cfg(not(feature = "actuarial"))]
fn export_actuarial_audit(_raw: Option<&str>, _format: OutputFormat) -> Result<String, String> {
    Err("Export kind `actuarial-audit` requires feature `actuarial`".to_string())
}

#[cfg(feature = "medicine")]
fn derive_waterfall_tier_specs(
    payload: &str,
    tier_count: usize,
) -> Vec<oxidizemath::medicine::win_ratio::waterfall_io::TierSpec> {
    use oxidizemath::medicine::win_ratio::waterfall_io::{
        MAX_WIN_RATIO_TIERS, TierComparatorKind, TierSpec,
    };
    let active_tiers = tier_count.min(MAX_WIN_RATIO_TIERS);
    let cleaned = oxidizemath::export::strip_utf8_bom(payload);
    let header_labels: Vec<String> = cleaned
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .and_then(|first_line| {
            let delim = if first_line.contains('\t') { '\t' } else { ',' };
            let mut cols = first_line.split(delim);
            let first = cols.next()?.trim().trim_matches('"');
            let is_header = first.eq_ignore_ascii_case("arm")
                || first.eq_ignore_ascii_case("group")
                || first.eq_ignore_ascii_case("cohort");
            is_header.then(|| {
                cols.map(|c| c.trim().trim_matches('"').chars().take(64).collect())
                    .collect()
            })
        })
        .unwrap_or_default();
    (0..active_tiers)
        .map(|idx| {
            let label = header_labels
                .get(idx)
                .map(String::as_str)
                .filter(|s| !s.is_empty())
                .map_or_else(|| format!("Tier {}", idx + 1), str::to_string);
            TierSpec::new(&label, TierComparatorKind::HigherIsBetter, 0.0)
        })
        .collect()
}

#[cfg(feature = "medicine")]
fn export_waterfall(raw: Option<&str>, format: OutputFormat) -> Result<String, String> {
    use oxidizemath::medicine::win_ratio::waterfall_io::{
        PairingMode, evaluate_cohort, format_waterfall_csv, format_waterfall_json,
        parse_win_ratio_cohort,
    };
    let payload =
        raw.unwrap_or("arm,survival_days\ntreatment,120\ntreatment,95\ncontrol,60\ncontrol,80\n");
    let cohort = parse_win_ratio_cohort(payload).map_err(|e| e.to_string())?;
    let specs = derive_waterfall_tier_specs(payload, cohort.tier_count);
    let eval =
        evaluate_cohort(&cohort, &specs, PairingMode::Unmatched).map_err(|e| e.to_string())?;
    match format {
        OutputFormat::Json => Ok(format_waterfall_json(&eval, &specs)),
        OutputFormat::Csv => Ok(format_waterfall_csv(&eval, &specs)),
        other => Err(format!(
            "Export kind `waterfall` only supports `--format csv` or `--format json` (got {other:?})"
        )),
    }
}

#[cfg(not(feature = "medicine"))]
fn export_waterfall(_raw: Option<&str>, _format: OutputFormat) -> Result<String, String> {
    Err("Export kind `waterfall` requires feature `medicine`".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_wav_sine_freq_validates_explicit_input() {
        assert_eq!(parse_wav_sine_freq(None).unwrap(), 440.0);
        assert_eq!(parse_wav_sine_freq(Some("880.0\n")).unwrap(), 880.0);
        assert!(parse_wav_sine_freq(Some("")).is_err());
        assert!(parse_wav_sine_freq(Some("not-a-number")).is_err());
        assert!(parse_wav_sine_freq(Some("NaN")).is_err());
        assert!(parse_wav_sine_freq(Some("inf")).is_err());
        assert!(parse_wav_sine_freq(Some("0")).is_err());
        assert!(parse_wav_sine_freq(Some("-440")).is_err());
    }
}
