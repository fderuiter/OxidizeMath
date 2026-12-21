//! Headless artifact export subcommand (`oxidize-cli export`) for CSV/JSON tables,
//! WGSL shaders, stereo PCM16 WAV audio, actuarial audit reports, and win-ratio waterfalls.

use crate::cli::OutputFormat;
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
    format: OutputFormat,
) -> Result<(), String> {
    let raw = read_optional_input(input)?;
    if kind == "wav-sine" {
        return export_wav_sine(raw.as_deref(), output);
    }
    let text = render_text_export(kind, raw.as_deref(), format)?;
    write_output(output, &text)
}

pub(crate) fn render_text_export(
    kind: &str,
    raw: Option<&str>,
    format: OutputFormat,
) -> Result<String, String> {
    match kind {
        "table" => export_table(raw, format),
        "shader-domain-coloring" => export_domain_coloring_shader(raw),
        "shader-fractal" => export_fractal_shader(raw),
        "shader-pde-compute" => export_pde_compute_shader(),
        "actuarial-audit" => export_actuarial_audit(raw, format),
        "waterfall" => export_waterfall(raw, format),
        other => Err(format!(
            "Unknown export kind `{other}`. Supported: table, shader-domain-coloring, shader-fractal, shader-pde-compute, wav-sine, actuarial-audit, waterfall"
        )),
    }
}

fn export_table(raw: Option<&str>, format: OutputFormat) -> Result<String, String> {
    let payload = raw
        .unwrap_or(r#"{"name":"sample","headers":["x","y"],"rows":[[0.0,1.0],[1.0,2.718281828]]}"#);
    let val: Value =
        serde_json::from_str(payload).map_err(|e| format!("Invalid table JSON input: {e}"))?;
    let name = val
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("table")
        .to_string();
    let headers: Vec<String> = val
        .get("headers")
        .and_then(Value::as_array)
        .ok_or_else(|| "Table JSON missing `headers` array".to_string())?
        .iter()
        .map(|h| h.as_str().unwrap_or("").to_string())
        .collect();
    let rows: Vec<Vec<ExportCell>> = val
        .get("rows")
        .and_then(Value::as_array)
        .ok_or_else(|| "Table JSON missing `rows` array".to_string())?
        .iter()
        .map(|r| {
            r.as_array()
                .map(|cells| {
                    cells
                        .iter()
                        .map(|c| match c {
                            Value::Number(n) => ExportCell::Float(n.as_f64().unwrap_or(0.0)),
                            Value::String(s) => ExportCell::Text(s.clone()),
                            Value::Bool(b) => ExportCell::Text(b.to_string()),
                            _ => ExportCell::Text(c.to_string()),
                        })
                        .collect()
                })
                .unwrap_or_default()
        })
        .collect();
    let table = ExportTable {
        name,
        headers,
        rows,
    };
    match format {
        OutputFormat::Json => format_tables_json(&[table])
            .ok_or_else(|| "Table export produced empty JSON".to_string()),
        _ => {
            format_tables_csv(&[table]).ok_or_else(|| "Table export produced empty CSV".to_string())
        }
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
fn export_actuarial_audit(raw: Option<&str>, format: OutputFormat) -> Result<String, String> {
    let csv_tri = raw.unwrap_or("100,150,180\n120,175\n140\n");
    let tri = oxidizemath::actuarial::io::parse_loss_triangle_payload("claims.csv", csv_tri)
        .map_err(|e| e.to_string())?;
    let mack =
        oxidizemath::actuarial::reserving::mack_chain_ladder(&tri).map_err(|e| e.to_string())?;
    let summary = oxidizemath::actuarial::io::ActuarialAuditSummary {
        a_x: 0.0,
        discrete_reserve_t: 0.0,
        thiele_reserve_t: 0.0,
        pareto_ruin_at_u: 0.0,
        exp_ruin_at_u: 0.0,
        xl_expected_loss: 0.0,
        total_paid: mack.total_paid,
        total_ibnr: mack.total_ibnr,
        total_ultimate: mack.total_ultimate,
        credibility_premium: 0.0,
        scr_995: 0.0,
        pml_996: 0.0,
        p_clayton: 0.0,
        clayton_amp: 0.0,
        p_student_t: 0.0,
    };
    match format {
        OutputFormat::Json => Ok(oxidizemath::actuarial::io::format_actuarial_json(
            r#"{"source":"cli"}"#,
            &summary,
        )),
        _ => Ok(oxidizemath::actuarial::io::format_actuarial_csv(
            &summary,
            Some("ChainLadderCli"),
        )),
    }
}

#[cfg(not(feature = "actuarial"))]
fn export_actuarial_audit(_raw: Option<&str>, _format: OutputFormat) -> Result<String, String> {
    Err("Export kind `actuarial-audit` requires feature `actuarial`".to_string())
}

#[cfg(feature = "medicine")]
fn export_waterfall(raw: Option<&str>, format: OutputFormat) -> Result<String, String> {
    use oxidizemath::medicine::win_ratio::waterfall_io::{
        PairingMode, TierComparatorKind, TierSpec, evaluate_cohort, format_waterfall_csv,
        format_waterfall_json, parse_win_ratio_cohort,
    };
    let payload =
        raw.unwrap_or("arm,survival_days\ntreatment,120\ntreatment,95\ncontrol,60\ncontrol,80\n");
    let specs = vec![TierSpec::new(
        "Survival Days",
        TierComparatorKind::HigherIsBetter,
        0.0,
    )];
    let cohort = parse_win_ratio_cohort(payload).map_err(|e| e.to_string())?;
    let eval =
        evaluate_cohort(&cohort, &specs, PairingMode::Unmatched).map_err(|e| e.to_string())?;
    match format {
        OutputFormat::Json => Ok(format_waterfall_json(&eval, &specs)),
        _ => Ok(format_waterfall_csv(&eval, &specs)),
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
