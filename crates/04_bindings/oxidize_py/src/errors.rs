//! Typed Python exception hierarchy mapped from [`oxidizemath::error::Error`] and [`math_diagnostics::Diagnostic`].
// [cite:engine_linalg]
// [cite:engine_opt]
// [cite:engine_diffeq]
// [cite:engine_graph]
// [cite:engine_pde]
// [cite:math_commons]

use crate::extract_diagnostic_summary;
use oxidizemath::error::Error;
use pyo3::create_exception;
use pyo3::exceptions::PyException;
use pyo3::prelude::*;
use pyo3::types::PyDict;

create_exception!(
    oxidize_py,
    OxidizeMathError,
    PyException,
    "Base exception for all OxidizeMath solver and domain errors."
);
create_exception!(
    oxidize_py,
    LinalgError,
    OxidizeMathError,
    "Raised when a linear algebra solver encounters a singular, indefinite, or non-conforming matrix."
);
create_exception!(
    oxidize_py,
    OptError,
    OxidizeMathError,
    "Raised when a curve-fitting or optimization solver encounters invalid inputs or fails to converge."
);
create_exception!(
    oxidize_py,
    DiffeqError,
    OxidizeMathError,
    "Raised when an ODE or SDE integrator encounters an invalid step size, state, or buffer."
);
create_exception!(
    oxidize_py,
    PdeError,
    OxidizeMathError,
    "Raised when a PDE or FFT solver encounters an invalid grid dimension or parameter."
);
create_exception!(
    oxidize_py,
    GraphError,
    OxidizeMathError,
    "Raised when a CSR graph solver encounters invalid structure, weights, or cycle constraints."
);
create_exception!(
    oxidize_py,
    DomainValidationError,
    OxidizeMathError,
    "Raised when a NumPy array violates contiguity, shape, or domain invariants."
);

/// Registers all OxidizeMath Python exception types on the `_oxidize_py` module.
pub fn register_exceptions(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("OxidizeMathError", py.get_type::<OxidizeMathError>())?;
    m.add("LinalgError", py.get_type::<LinalgError>())?;
    m.add("OptError", py.get_type::<OptError>())?;
    m.add("DiffeqError", py.get_type::<DiffeqError>())?;
    m.add("PdeError", py.get_type::<PdeError>())?;
    m.add("GraphError", py.get_type::<GraphError>())?;
    m.add(
        "DomainValidationError",
        py.get_type::<DomainValidationError>(),
    )?;
    Ok(())
}

fn attach_diagnostic_attrs(
    py: Python<'_>,
    py_err: PyErr,
    error_type: &str,
    severity: &str,
    metadata: &std::collections::HashMap<String, String>,
) -> PyErr {
    let value = py_err.value(py);
    let _ = value.setattr("error_type", error_type);
    let _ = value.setattr("severity", severity);
    let dict = PyDict::new(py);
    for (k, v) in metadata {
        let _ = dict.set_item(k, v);
    }
    let _ = value.setattr("metadata", dict);
    py_err
}

/// Converts an [`oxidizemath::error::Error`] into a typed Python exception carrying diagnostic fields.
#[must_use]
pub fn to_py_err(py: Python<'_>, err: &Error) -> PyErr {
    let msg = err.to_string();
    let (severity, metadata) = extract_diagnostic_summary(err);
    let error_type = metadata
        .get("error_type")
        .cloned()
        .unwrap_or_else(|| String::from("OxidizeMathError"));
    let py_err = match err {
        Error::Linalg(_) => LinalgError::new_err(msg),
        Error::Fit(_) | Error::Opt(_) => OptError::new_err(msg),
        Error::Diffeq(_) | Error::Kalman(_) => DiffeqError::new_err(msg),
        Error::Pde(_) | Error::Spectral(_) => PdeError::new_err(msg),
        Error::Graph(_) => GraphError::new_err(msg),
        _ => OxidizeMathError::new_err(msg),
    };
    attach_diagnostic_attrs(py, py_err, &error_type, &severity, &metadata)
}

/// Constructs a `DomainValidationError` for Python/NumPy boundary validation failures (e.g. non-contiguous arrays).
#[must_use]
pub fn validation_py_err(py: Python<'_>, code: &str, message: &str) -> PyErr {
    let mut metadata = std::collections::HashMap::new();
    metadata.insert(
        String::from("error_type"),
        String::from("DomainValidationError"),
    );
    metadata.insert(String::from("code"), String::from(code));
    metadata.insert(String::from("description"), String::from(message));
    let py_err = DomainValidationError::new_err(message.to_string());
    attach_diagnostic_attrs(py, py_err, "DomainValidationError", "ERROR", &metadata)
}
