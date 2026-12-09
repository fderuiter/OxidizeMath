//! Tier 2 engine solvers consumed strictly through `oxidizemath::*`.

use crate::io::{SolverOutput, check_finite, check_grid_size, check_iterations, check_tolerance};
use crate::solvers::SolverDescriptor;
use oxidizemath::engine_diffeq::{OdeSystem, Rk4Stepper};
use oxidizemath::engine_linalg::{lu_determinant, lu_factor_in_place, lu_solve_factored};
use oxidizemath::engine_pde::{BoundaryCondition, CrankNicolsonStepper};
use oxidizemath::engine_spectral::radix2::try_fft_radix2_interleaved_inplace;
use oxidizemath::engine_symbolic::{poly_degree, poly_derivative_into, poly_eval_horner};
use oxidizemath::fit::{FitModel, fit_model};
use oxidizemath::math_memory::OwnedByteArena;
use oxidizemath::registry::TOLERANCE_STANDARD;
use serde::Deserialize;
use serde_json::{Map, Value, json};

pub(crate) fn engine_descriptors() -> Vec<SolverDescriptor> {
    vec![
        SolverDescriptor {
            id: "linalg_lu",
            tier: "02_engines",
            crate_name: "engine_linalg",
            required_feature: None,
            available: true,
            outputs: "json,csv",
            description: "Partial-pivoting LU linear solve Ax = b and determinant",
        },
        SolverDescriptor {
            id: "opt_linear_fit",
            tier: "02_engines",
            crate_name: "engine_opt",
            required_feature: None,
            available: true,
            outputs: "json,csv",
            description: "Least-squares curve fitting (linear/polynomial) from JSON or CSV points",
        },
        SolverDescriptor {
            id: "diffeq_rk4",
            tier: "02_engines",
            crate_name: "engine_diffeq",
            required_feature: None,
            available: true,
            outputs: "json,csv",
            description: "4th-order Runge-Kutta harmonic oscillator integration",
        },
        SolverDescriptor {
            id: "pde_heat_1d",
            tier: "02_engines",
            crate_name: "engine_pde",
            required_feature: None,
            available: true,
            outputs: "json,csv",
            description: "1D Crank-Nicolson parabolic heat diffusion stepper",
        },
        SolverDescriptor {
            id: "spectral_fft",
            tier: "02_engines",
            crate_name: "engine_spectral",
            required_feature: None,
            available: true,
            outputs: "json,csv",
            description: "Radix-2 1D Cooley-Tukey FFT magnitude spectrum",
        },
        SolverDescriptor {
            id: "symbolic_poly",
            tier: "02_engines",
            crate_name: "engine_symbolic",
            required_feature: None,
            available: true,
            outputs: "json,csv",
            description: "Horner univariate polynomial evaluation and symbolic derivative",
        },
    ]
}

pub(crate) fn try_run_engine(id: &str, payload: &Value) -> Option<Result<SolverOutput, String>> {
    match id {
        "linalg_lu" => Some(run_linalg_lu(payload)),
        "opt_linear_fit" => Some(run_opt_linear_fit(payload)),
        "diffeq_rk4" => Some(run_diffeq_rk4(payload)),
        "pde_heat_1d" => Some(run_pde_heat_1d(payload)),
        "spectral_fft" => Some(run_spectral_fft(payload)),
        "symbolic_poly" => Some(run_symbolic_poly(payload)),
        _ => None,
    }
}

#[derive(Deserialize)]
struct LinalgLuInput {
    #[serde(default = "default_lu_matrix")]
    matrix: Vec<f64>,
    #[serde(default = "default_lu_rhs")]
    rhs: Vec<f64>,
    #[serde(default = "default_tol")]
    tolerance: f64,
}

fn default_lu_matrix() -> Vec<f64> {
    vec![2.0, 1.0, 5.0, 3.0]
}
fn default_lu_rhs() -> Vec<f64> {
    vec![3.0, 8.0]
}
fn default_tol() -> f64 {
    TOLERANCE_STANDARD
}

fn run_linalg_lu(payload: &Value) -> Result<SolverOutput, String> {
    let cfg: LinalgLuInput = serde_json::from_value(payload.clone())
        .map_err(|e| format!("Invalid linalg_lu input: {e}"))?;
    let n = check_grid_size("rhs.len", cfg.rhs.len(), 1)?;
    if cfg.matrix.len() != n * n {
        return Err(format!(
            "`matrix` length {} must equal n*n ({})",
            cfg.matrix.len(),
            n * n
        ));
    }
    let tol = check_tolerance("tolerance", cfg.tolerance)?;
    let mut lu = cfg.matrix;
    for &v in lu.iter().chain(cfg.rhs.iter()) {
        check_finite("matrix/rhs", v)?;
    }
    let mut pivots = vec![0_usize; n];
    let parity = lu_factor_in_place(&mut lu, n, &mut pivots, tol)
        .map_err(|e| format!("LU factorization failed: {e}"))?;
    let det = lu_determinant(&lu, n, parity).map_err(|e| format!("LU determinant failed: {e}"))?;
    let mut x = vec![0.0_f64; n];
    lu_solve_factored(&lu, n, &pivots, &cfg.rhs, &mut x)
        .map_err(|e| format!("LU solve failed: {e}"))?;
    let mut metrics = Map::new();
    metrics.insert("dimension".to_string(), json!(n));
    metrics.insert("determinant".to_string(), json!(det));
    metrics.insert("solution".to_string(), json!(x));
    let series = x.iter().enumerate().map(|(i, &v)| [i as f64, v]).collect();
    Ok(SolverOutput {
        solver: "linalg_lu",
        metrics,
        series,
        obj_mesh: None,
    })
}

#[derive(Deserialize)]
struct OptFitInput {
    #[serde(default = "default_fit_points")]
    points: Vec<[f64; 2]>,
    #[serde(default = "default_fit_degree")]
    degree: usize,
}

fn default_fit_points() -> Vec<[f64; 2]> {
    vec![[0.0, 1.0], [1.0, 3.0], [2.0, 5.0], [3.0, 7.0]]
}
fn default_fit_degree() -> usize {
    1
}

fn run_opt_linear_fit(payload: &Value) -> Result<SolverOutput, String> {
    let cfg: OptFitInput = serde_json::from_value(payload.clone())
        .map_err(|e| format!("Invalid opt_linear_fit input: {e}"))?;
    check_grid_size("points.len", cfg.points.len(), 2)?;
    for &[x, y] in &cfg.points {
        check_finite("x", x)?;
        check_finite("y", y)?;
    }
    let model = FitModel::from_degree(cfg.degree)
        .map_err(|e| format!("Unsupported polynomial degree {}: {e}", cfg.degree))?;
    let result =
        fit_model(&cfg.points, model, false).map_err(|e| format!("Curve fit failed: {e}"))?;
    let mut metrics = Map::new();
    metrics.insert("degree".to_string(), json!(cfg.degree));
    metrics.insert("coefficients".to_string(), json!(result.coefficients()));
    metrics.insert("r_squared".to_string(), json!(result.r_squared));
    metrics.insert("rmse".to_string(), json!(result.rmse));
    metrics.insert("formula".to_string(), json!(result.format_formula()));
    let series = cfg
        .points
        .iter()
        .map(|&[x, _]| [x, result.eval(x)])
        .collect();
    Ok(SolverOutput {
        solver: "opt_linear_fit",
        metrics,
        series,
        obj_mesh: None,
    })
}

struct HarmonicOscillator {
    omega_sq: f64,
}

impl OdeSystem<f64> for HarmonicOscillator {
    fn state_dim(&self) -> usize {
        2
    }

    fn rhs(&self, _t: f64, state: &[f64], out: &mut [f64]) {
        out[0] = state[1];
        out[1] = -self.omega_sq * state[0];
    }
}

#[derive(Deserialize)]
struct DiffeqRk4Input {
    #[serde(default = "default_omega")]
    omega: f64,
    #[serde(default = "default_x0")]
    x0: f64,
    #[serde(default)]
    v0: f64,
    #[serde(default = "default_dt")]
    dt: f64,
    #[serde(default = "default_ode_steps")]
    steps: usize,
}

fn default_omega() -> f64 {
    1.0
}
fn default_x0() -> f64 {
    1.0
}
fn default_dt() -> f64 {
    0.01
}
fn default_ode_steps() -> usize {
    100
}

fn run_diffeq_rk4(payload: &Value) -> Result<SolverOutput, String> {
    let cfg: DiffeqRk4Input = serde_json::from_value(payload.clone())
        .map_err(|e| format!("Invalid diffeq_rk4 input: {e}"))?;
    let omega = check_finite("omega", cfg.omega)?;
    let x0 = check_finite("x0", cfg.x0)?;
    let v0 = check_finite("v0", cfg.v0)?;
    let dt = check_finite("dt", cfg.dt)?;
    if dt <= 0.0 {
        return Err("`dt` must be strictly positive".to_string());
    }
    let steps = check_iterations("steps", cfg.steps, 1)?;
    let sys = HarmonicOscillator {
        omega_sq: omega * omega,
    };
    let solver = Rk4Stepper::new();
    let mut workspace = OwnedByteArena::with_capacity(Rk4Stepper::scratch_len(2) * 16 + 256);
    let mut state = [x0, v0];
    let mut series = Vec::with_capacity(steps + 1);
    series.push([0.0, state[0]]);
    for step in 0..steps {
        let t = (step as f64) * dt;
        solver
            .try_step(&sys, t, dt, &mut state, &mut workspace)
            .map_err(|e| format!("RK4 step failed: {e}"))?;
        series.push([((step + 1) as f64) * dt, state[0]]);
    }
    let energy = 0.5 * (state[1] * state[1] + omega * omega * state[0] * state[0]);
    let mut metrics = Map::new();
    metrics.insert("final_t".to_string(), json!((steps as f64) * dt));
    metrics.insert("final_x".to_string(), json!(state[0]));
    metrics.insert("final_v".to_string(), json!(state[1]));
    metrics.insert("energy".to_string(), json!(energy));
    Ok(SolverOutput {
        solver: "diffeq_rk4",
        metrics,
        series,
        obj_mesh: None,
    })
}

#[derive(Deserialize)]
struct PdeHeat1dInput {
    #[serde(default = "default_pde_n")]
    grid_size: usize,
    #[serde(default = "default_alpha")]
    diffusivity: f64,
    #[serde(default = "default_pde_dt")]
    dt: f64,
    #[serde(default = "default_pde_dx")]
    dx: f64,
    #[serde(default = "default_pde_steps")]
    steps: usize,
}

fn default_pde_n() -> usize {
    32
}
fn default_alpha() -> f64 {
    0.1
}
fn default_pde_dt() -> f64 {
    0.01
}
fn default_pde_dx() -> f64 {
    0.1
}
fn default_pde_steps() -> usize {
    20
}

fn run_pde_heat_1d(payload: &Value) -> Result<SolverOutput, String> {
    let cfg: PdeHeat1dInput = serde_json::from_value(payload.clone())
        .map_err(|e| format!("Invalid pde_heat_1d input: {e}"))?;
    let n = check_grid_size("grid_size", cfg.grid_size, 4)?;
    let steps = check_iterations("steps", cfg.steps, 1)?;
    let alpha = check_finite("diffusivity", cfg.diffusivity)?;
    let dt = check_finite("dt", cfg.dt)?;
    let dx = check_finite("dx", cfg.dx)?;
    let solver = CrankNicolsonStepper::try_new(TOLERANCE_STANDARD, 500)
        .map_err(|e| format!("Crank-Nicolson init failed: {e}"))?;
    let mut u: Vec<f64> = (0..n)
        .map(|i| ((i as f64) * std::f64::consts::PI / ((n - 1) as f64)).sin())
        .collect();
    let mut workspace = OwnedByteArena::with_capacity(n * 64 + 1024);
    for _ in 0..steps {
        solver
            .step_1d(
                &mut u,
                dx,
                alpha,
                dt,
                BoundaryCondition::Dirichlet(0.0),
                &mut workspace,
            )
            .map_err(|e| format!("Crank-Nicolson step failed: {e}"))?;
    }
    let peak = u.iter().copied().fold(0.0_f64, f64::max);
    let mut metrics = Map::new();
    metrics.insert("grid_size".to_string(), json!(n));
    metrics.insert("steps".to_string(), json!(steps));
    metrics.insert("peak_temperature".to_string(), json!(peak));
    metrics.insert("midpoint_temperature".to_string(), json!(u[n / 2]));
    let series = u
        .iter()
        .enumerate()
        .map(|(i, &val)| [(i as f64) * dx, val])
        .collect();
    Ok(SolverOutput {
        solver: "pde_heat_1d",
        metrics,
        series,
        obj_mesh: None,
    })
}

#[derive(Deserialize)]
struct SpectralFftInput {
    #[serde(default = "default_fft_signal")]
    values: Vec<f64>,
}

fn default_fft_signal() -> Vec<f64> {
    vec![1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0]
}

fn run_spectral_fft(payload: &Value) -> Result<SolverOutput, String> {
    let cfg: SpectralFftInput = serde_json::from_value(payload.clone())
        .map_err(|e| format!("Invalid spectral_fft input: {e}"))?;
    let n = check_grid_size("values.len", cfg.values.len(), 2)?;
    if !n.is_power_of_two() {
        return Err(format!(
            "`values.len`={n} must be a power of two for radix-2 FFT"
        ));
    }
    let mut interleaved = Vec::with_capacity(2 * n);
    for &v in &cfg.values {
        interleaved.push(check_finite("values", v)?);
        interleaved.push(0.0);
    }
    try_fft_radix2_interleaved_inplace(&mut interleaved, n, false)
        .map_err(|e| format!("Radix-2 FFT failed: {e}"))?;
    let mut mags = Vec::with_capacity(n);
    for k in 0..n {
        mags.push(interleaved[2 * k].hypot(interleaved[2 * k + 1]));
    }
    let max_mag = mags.iter().copied().fold(0.0_f64, f64::max);
    let mut metrics = Map::new();
    metrics.insert("bins".to_string(), json!(n));
    metrics.insert("dc_magnitude".to_string(), json!(mags[0]));
    metrics.insert("max_magnitude".to_string(), json!(max_mag));
    let series = mags
        .iter()
        .enumerate()
        .map(|(k, &m)| [k as f64, m])
        .collect();
    Ok(SolverOutput {
        solver: "spectral_fft",
        metrics,
        series,
        obj_mesh: None,
    })
}

#[derive(Deserialize)]
struct SymbolicPolyInput {
    #[serde(default = "default_poly_coeffs")]
    coefficients: Vec<f64>,
    #[serde(default = "default_poly_x")]
    x: f64,
}

fn default_poly_coeffs() -> Vec<f64> {
    vec![1.0, 2.0, 3.0]
}
fn default_poly_x() -> f64 {
    2.0
}

fn run_symbolic_poly(payload: &Value) -> Result<SolverOutput, String> {
    let cfg: SymbolicPolyInput = serde_json::from_value(payload.clone())
        .map_err(|e| format!("Invalid symbolic_poly input: {e}"))?;
    let n = check_grid_size("coefficients.len", cfg.coefficients.len(), 1)?;
    for &c in &cfg.coefficients {
        check_finite("coefficients", c)?;
    }
    let x = check_finite("x", cfg.x)?;
    let value = poly_eval_horner(&cfg.coefficients, x);
    let degree = poly_degree(&cfg.coefficients, TOLERANCE_STANDARD);
    let mut deriv = vec![0.0_f64; n.saturating_sub(1).max(1)];
    let dlen = poly_derivative_into(&cfg.coefficients, &mut deriv, TOLERANCE_STANDARD)
        .map_err(|e| format!("Polynomial derivative failed: {e}"))?;
    deriv.truncate(dlen);
    let deriv_value = if deriv.is_empty() {
        0.0
    } else {
        poly_eval_horner(&deriv, x)
    };
    let mut metrics = Map::new();
    metrics.insert("degree".to_string(), json!(degree));
    metrics.insert("x".to_string(), json!(x));
    metrics.insert("value".to_string(), json!(value));
    metrics.insert("derivative_value".to_string(), json!(deriv_value));
    metrics.insert("derivative_coefficients".to_string(), json!(deriv));
    Ok(SolverOutput {
        solver: "symbolic_poly",
        metrics,
        series: vec![[x, value]],
        obj_mesh: None,
    })
}
