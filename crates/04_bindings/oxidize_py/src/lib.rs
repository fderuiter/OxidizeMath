#![doc = include_str!("../README.md")]
// [cite:engine_linalg]
// [cite:engine_opt]
// [cite:engine_diffeq]
// [cite:engine_graph]
// [cite:engine_pde]

#[cfg(not(target_arch = "wasm32"))]
/// Typed Python exception hierarchy carrying [`math_diagnostics::Diagnostic`] metadata.
pub mod errors;
#[cfg(not(target_arch = "wasm32"))]
/// Headless CSV/JSON/WGSL/WAV exporters and empirical CSV/JSON domain calibrators.
pub mod export_calibrators;
#[cfg(not(target_arch = "wasm32"))]
/// Zero-copy NumPy PyO3 CSR graph solver entrypoints with GIL detachment.
pub mod graph_solvers;
#[cfg(not(target_arch = "wasm32"))]
/// Zero-copy NumPy PyO3 solver entrypoints with GIL detachment.
pub mod solvers;

use math_diagnostics::Diagnostic;
use oxidizemath::engine_opt::fit::FitModel;
use oxidizemath::engine_pde::BoundaryCondition;
use oxidizemath::error::{Error, FitError, PdeError, Result};

/// Parses a case-insensitive canonical curve-fitting model name into [`FitModel`].
///
/// # Example
///
/// ```rust
/// use oxidize_py::parse_fit_model;
/// use oxidizemath::engine_opt::fit::FitModel;
///
/// assert_eq!(parse_fit_model("quadratic").expect("quadratic"), FitModel::Quadratic);
/// assert!(parse_fit_model("unknown").is_err());
/// ```
pub fn parse_fit_model(name: &str) -> Result<FitModel> {
    match name.to_ascii_lowercase().as_str() {
        "linear" => Ok(FitModel::Linear),
        "quadratic" => Ok(FitModel::Quadratic),
        "cubic" => Ok(FitModel::Cubic),
        "quartic" => Ok(FitModel::Quartic),
        "exponential" => Ok(FitModel::Exponential),
        "power_law" | "powerlaw" => Ok(FitModel::PowerLaw),
        "logarithmic" => Ok(FitModel::Logarithmic),
        "logistic" => Ok(FitModel::Logistic),
        "sinusoidal" => Ok(FitModel::Sinusoidal),
        _ => Err(FitError::InvalidDomain {
            reason: "unsupported fit model name",
        }
        .into()),
    }
}

/// Parses a case-insensitive 1D PDE boundary condition name into [`BoundaryCondition`].
///
/// # Example
///
/// ```rust
/// use oxidize_py::parse_boundary_condition;
/// use oxidizemath::engine_pde::BoundaryCondition;
///
/// assert_eq!(
///     parse_boundary_condition("dirichlet", 1.5).expect("dirichlet"),
///     BoundaryCondition::Dirichlet(1.5)
/// );
/// assert!(parse_boundary_condition("invalid", 0.0).is_err());
/// ```
pub fn parse_boundary_condition(name: &str, dirichlet_value: f64) -> Result<BoundaryCondition> {
    if !dirichlet_value.is_finite() {
        return Err(PdeError::InvalidParameter {
            parameter: "dirichlet_value",
        }
        .into());
    }
    match name.to_ascii_lowercase().as_str() {
        "periodic" => Ok(BoundaryCondition::Periodic),
        "neumann" => Ok(BoundaryCondition::Neumann),
        "dirichlet" => Ok(BoundaryCondition::Dirichlet(dirichlet_value)),
        _ => Err(PdeError::InvalidParameter { parameter: "bc" }.into()),
    }
}

/// Extracts structured diagnostic metadata key-value pairs from an [`oxidizemath::error::Error`].
///
/// # Example
///
/// ```rust
/// use oxidize_py::extract_diagnostic_summary;
/// use oxidizemath::solvers::solve_lu_f64;
///
/// let err = solve_lu_f64(&[1.0, 2.0, 2.0, 4.0], &[1.0, 2.0], &mut [0.0; 2], 2).unwrap_err();
/// let (sev, meta) = extract_diagnostic_summary(&err);
/// assert_eq!(sev, "ERROR");
/// assert!(!meta.is_empty());
/// ```
#[must_use]
pub fn extract_diagnostic_summary(
    err: &Error,
) -> (String, std::collections::HashMap<String, String>) {
    (err.severity().to_string(), err.metadata())
}

#[cfg(not(target_arch = "wasm32"))]
#[pyo3::pymodule]
fn _oxidize_py(
    py: pyo3::Python<'_>,
    m: &pyo3::Bound<'_, pyo3::types::PyModule>,
) -> pyo3::PyResult<()> {
    use pyo3::types::PyModuleMethods;

    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    errors::register_exceptions(py, m)?;
    solvers::register_functions(m)?;
    graph_solvers::register_graph_functions(m)?;
    export_calibrators::register_export_and_calibrator_functions(m)?;
    Ok(())
}

#[cfg(test)]
mod tests;
