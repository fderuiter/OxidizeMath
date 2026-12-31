//! PyO3 entrypoints exposing promoted headless exporters (CSV/JSON tables, WGSL shaders,
//! stereo PCM16 WAV) and empirical CSV/JSON domain calibrators.
// [cite:math_commons]
// [cite:engineering]
// [cite:finance]
// [cite:clinical_trials]
// [cite:win_ratio]
// [cite:economics]
// [cite:actuarial]

use crate::errors::validation_py_err;
use oxidizemath::ast::shader_foundry::{
    ShaderUniformDefaults, emit_domain_coloring_shader, emit_fractal_shader,
};
use oxidizemath::ast::shader_foundry_compute::{
    PdeComputeKinetics, PdeStencilComputeSpec, emit_pde_stencil_compute_wgsl,
};
use oxidizemath::ast::shader_preludes::ShaderTarget;
use oxidizemath::audio::{SonificationFrame, VoiceSpec, synthesize_frames_to_wav};
use oxidizemath::export::{
    ExportCell, ExportTable, escape_csv_field as core_escape_csv_field, format_tables_csv,
    format_tables_json,
};
use oxidizemath::math_commons::math_kernel::colormap::ShaderPalette;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyModule, PyModuleMethods};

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

/// Escapes a CSV field per RFC 4180 + CWE-1236 formula-injection neutralization.
#[pyfunction]
fn escape_csv_field(field: &str) -> String {
    core_escape_csv_field(field)
}

/// Formats a numeric table into a formula-safe CSV string.
#[pyfunction]
fn export_table_csv(
    py: Python<'_>,
    name: &str,
    headers: Vec<String>,
    rows: Vec<Vec<f64>>,
) -> PyResult<String> {
    let table = ExportTable {
        name: name.to_string(),
        headers,
        rows: rows
            .into_iter()
            .map(|r| r.into_iter().map(ExportCell::Float).collect())
            .collect(),
    };
    format_tables_csv(&[table])
        .ok_or_else(|| validation_py_err(py, "EXP-CSV", "empty table export"))
}

/// Formats a numeric table into a JSON string.
#[pyfunction]
fn export_table_json(
    py: Python<'_>,
    name: &str,
    headers: Vec<String>,
    rows: Vec<Vec<f64>>,
) -> PyResult<String> {
    let table = ExportTable {
        name: name.to_string(),
        headers,
        rows: rows
            .into_iter()
            .map(|r| r.into_iter().map(ExportCell::Float).collect())
            .collect(),
    };
    format_tables_json(&[table])
        .ok_or_else(|| validation_py_err(py, "EXP-JSON", "empty table export"))
}

/// Emits a standalone WebGPU `.wgsl` complex domain-coloring fragment shader.
#[pyfunction]
fn emit_domain_coloring_wgsl(py: Python<'_>, expr: &str) -> PyResult<String> {
    let parsed = oxidizemath::ast::parser::parse(expr)
        .map_err(|e| validation_py_err(py, "SHD-DOM", &e.to_string()))?;
    emit_domain_coloring_shader(ShaderTarget::Wgsl, &parsed, &default_shader_uniforms())
        .map_err(|e| validation_py_err(py, "SHD-DOM", &e.to_string()))
}

/// Emits a standalone WebGPU `.wgsl` fractal escape-time fragment shader.
#[pyfunction]
#[pyo3(signature = (expr, julia=false))]
fn emit_fractal_wgsl(py: Python<'_>, expr: &str, julia: bool) -> PyResult<String> {
    let parsed = oxidizemath::ast::parser::parse(expr)
        .map_err(|e| validation_py_err(py, "SHD-FRC", &e.to_string()))?;
    emit_fractal_shader(
        ShaderTarget::Wgsl,
        &parsed,
        julia,
        &default_shader_uniforms(),
    )
    .map_err(|e| validation_py_err(py, "SHD-FRC", &e.to_string()))
}

/// Emits a standalone 2D Gray-Scott reaction-diffusion WebGPU `@compute` WGSL kernel.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn emit_pde_compute_wgsl(
    py: Python<'_>,
    nx: u32,
    ny: u32,
    dt: f64,
    d_u: f64,
    d_v: f64,
    feed: f64,
    kill: f64,
) -> PyResult<String> {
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
        .map_err(|e| validation_py_err(py, "SHD-PDE", &e.to_string()))
}

/// Synthesizes a deterministic stereo PCM16 RIFF `WAVE` byte buffer for a pure sine tone.
#[pyfunction]
#[pyo3(signature = (freq_hz, samples=22050, sample_rate=44100))]
fn synthesize_sine_wav<'py>(
    py: Python<'py>,
    freq_hz: f32,
    samples: usize,
    sample_rate: u32,
) -> PyResult<Bound<'py, PyBytes>> {
    if !freq_hz.is_finite() || freq_hz <= 0.0 {
        return Err(validation_py_err(
            py,
            "AUD-FREQ",
            "freq_hz must be finite and strictly positive",
        ));
    }
    let wav = py.detach(|| {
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
            samples.clamp(64, 480_000),
            0.5,
        )
    });
    Ok(PyBytes::new(py, &wav))
}

/// Parses an empirical battery capacity-fade CSV and fits the NMC811 aging model.
#[pyfunction]
#[pyo3(signature = (csv_payload, dod_percent=60.0))]
fn calibrate_battery_csv(
    py: Python<'_>,
    csv_payload: &str,
    dod_percent: f64,
) -> PyResult<Py<PyDict>> {
    use oxidizemath::engineering::battery_degradation::{
        ChemistryPreset, DepthOfDischarge, ElectrochemicalAgingModel, io as bat_io,
    };
    if !dod_percent.is_finite() {
        return Err(validation_py_err(
            py,
            "BAT-DOD",
            "dod_percent must be finite",
        ));
    }
    let fit = py
        .detach(|| -> Result<_, String> {
            let model = ElectrochemicalAgingModel::from_preset(ChemistryPreset::Nmc811);
            bat_io::calibrate_from_csv(
                &model,
                csv_payload,
                DepthOfDischarge::new_clamped(dod_percent),
            )
            .map_err(|e| e.to_string())
        })
        .map_err(|msg| validation_py_err(py, "BAT-CSV", &msg))?;

    let out = PyDict::new(py);
    out.set_item("rows", fit.sample_count)?;
    out.set_item("fitted_n70_cycles", fit.fitted_n70_cycles)?;
    out.set_item("fitted_exponent_z", fit.fitted_exponent_z)?;
    out.set_item("rmse", fit.rmse)?;
    Ok(out.unbind())
}

/// Parses a cumulative loss triangle (CSV or JSON) and runs Mack Chain-Ladder reserving.
#[pyfunction]
fn calibrate_loss_triangle(py: Python<'_>, filename: &str, payload: &str) -> PyResult<Py<PyDict>> {
    let (size, mack) = py
        .detach(|| -> Result<_, String> {
            let tri = oxidizemath::actuarial::io::parse_loss_triangle_payload(filename, payload)
                .map_err(|e| e.to_string())?;
            let mack = oxidizemath::actuarial::reserving::mack_chain_ladder(&tri)
                .map_err(|e| e.to_string())?;
            Ok((tri.size, mack))
        })
        .map_err(|msg| validation_py_err(py, "ACT-TRI", &msg))?;

    let out = PyDict::new(py);
    out.set_item("origin_years", size)?;
    out.set_item("total_paid", mack.total_paid)?;
    out.set_item("total_ibnr", mack.total_ibnr)?;
    out.set_item("total_ultimate", mack.total_ultimate)?;
    Ok(out.unbind())
}

/// Parses a multi-arm clinical survival cohort CSV and returns arm counts.
#[pyfunction]
fn parse_survival_cohorts(py: Python<'_>, csv_payload: &str) -> PyResult<Py<PyDict>> {
    let (all_obs, arms) =
        oxidizemath::medicine::clinical_trials::survival_io::parse_survival_cohorts(
            csv_payload,
            "",
        )
        .map_err(|e| validation_py_err(py, "MED-SRV", &e.to_string()))?;
    let arm_counts = PyDict::new(py);
    for (arm_name, obs) in &arms {
        arm_counts.set_item(arm_name, obs.len())?;
    }
    let out = PyDict::new(py);
    out.set_item("single_arm_n", all_obs.len())?;
    out.set_item("arm_count", arms.len())?;
    out.set_item("total_subjects", all_obs.len())?;
    out.set_item("arms", arm_counts)?;
    Ok(out.unbind())
}

/// Parses a CSV/JSON Win Ratio cohort and computes hierarchical Win Ratio statistics.
#[pyfunction]
#[pyo3(signature = (filename, payload, alpha=0.05))]
fn calibrate_win_ratio_cohort(
    py: Python<'_>,
    filename: &str,
    payload: &str,
    alpha: f64,
) -> PyResult<Py<PyDict>> {
    let analysis = py
        .detach(|| {
            oxidizemath::medicine::win_ratio::cohort_io::load_and_analyze_cohort(
                filename, payload, alpha, None,
            )
            .map_err(|e| e.to_string())
        })
        .map_err(|msg| validation_py_err(py, "MED-WR", &msg))?;

    let out = PyDict::new(py);
    out.set_item("treatment_n", analysis.treatment.len())?;
    out.set_item("control_n", analysis.control.len())?;
    out.set_item("win_ratio", analysis.summary.win_ratio)?;
    out.set_item("net_benefit", analysis.summary.net_benefit)?;
    out.set_item("p_value", analysis.summary.p_value)?;
    Ok(out.unbind())
}

/// Parses a multi-asset return series (CSV or JSON) and calibrates annualized parameters.
#[pyfunction]
#[pyo3(signature = (filename, payload, periods_per_year=252.0))]
fn calibrate_portfolio_returns(
    py: Python<'_>,
    filename: &str,
    payload: &str,
    periods_per_year: f64,
) -> PyResult<Py<PyDict>> {
    if !periods_per_year.is_finite() || periods_per_year <= 0.0 {
        return Err(validation_py_err(
            py,
            "FIN-FREQ",
            "periods_per_year must be finite and strictly positive",
        ));
    }
    let dt = 1.0 / periods_per_year;
    let cal = py
        .detach(|| {
            oxidizemath::finance::portfolio_io::parse_return_series_payload(filename, payload, dt)
                .map_err(|e| e.to_string())
        })
        .map_err(|msg| validation_py_err(py, "FIN-RET", &msg))?;

    let names: Vec<String> = cal.assets.iter().map(|a| a.label.clone()).collect();
    let mu: Vec<f64> = cal.assets.iter().map(|a| a.mu).collect();
    let sigma: Vec<f64> = cal.assets.iter().map(|a| a.sigma).collect();
    let marginal_u: Vec<f64> = cal.assets.iter().map(|a| a.marginal_u).collect();
    let out = PyDict::new(py);
    out.set_item("observations", cal.summary.row_count)?;
    out.set_item("asset_count", cal.assets.len())?;
    out.set_item("assets", names)?;
    out.set_item("mu", mu)?;
    out.set_item("sigma", sigma)?;
    out.set_item("marginal_u", marginal_u)?;
    out.set_item("corr_upper", cal.corr_upper)?;
    out.set_item("mean_rho", cal.mean_rho)?;
    Ok(out.unbind())
}

/// Parses a Glicko-2 CSV or JSON match log and returns roster, period, and match counts.
#[pyfunction]
fn parse_glicko2_match_log(py: Python<'_>, payload: &str) -> PyResult<Py<PyDict>> {
    let (cfg, matches) =
        oxidizemath::economics::game_theory::glicko2_io::parse_match_log_str(payload)
            .map_err(|e| validation_py_err(py, "ECO-GLK", &e.to_string()))?;
    let out = PyDict::new(py);
    out.set_item("players", cfg.players.len())?;
    out.set_item("periods", cfg.periods.len())?;
    out.set_item("matches", matches)?;
    Ok(out.unbind())
}

/// Registers promoted headless export and empirical calibrator functions onto `_oxidize_py`.
pub fn register_export_and_calibrator_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(escape_csv_field, m)?)?;
    m.add_function(wrap_pyfunction!(export_table_csv, m)?)?;
    m.add_function(wrap_pyfunction!(export_table_json, m)?)?;
    m.add_function(wrap_pyfunction!(emit_domain_coloring_wgsl, m)?)?;
    m.add_function(wrap_pyfunction!(emit_fractal_wgsl, m)?)?;
    m.add_function(wrap_pyfunction!(emit_pde_compute_wgsl, m)?)?;
    m.add_function(wrap_pyfunction!(synthesize_sine_wav, m)?)?;
    m.add_function(wrap_pyfunction!(calibrate_battery_csv, m)?)?;
    m.add_function(wrap_pyfunction!(calibrate_loss_triangle, m)?)?;
    m.add_function(wrap_pyfunction!(parse_survival_cohorts, m)?)?;
    m.add_function(wrap_pyfunction!(calibrate_win_ratio_cohort, m)?)?;
    m.add_function(wrap_pyfunction!(calibrate_portfolio_returns, m)?)?;
    m.add_function(wrap_pyfunction!(parse_glicko2_match_log, m)?)?;
    Ok(())
}
