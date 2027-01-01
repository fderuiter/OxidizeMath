//! Zero-copy NumPy PyO3 solver entrypoints detaching the Python GIL during execution.
// [cite:engine_linalg]
// [cite:engine_opt]
// [cite:engine_diffeq]
// [cite:engine_pde]

use crate::errors::{to_py_err, validation_py_err};
use crate::{parse_boundary_condition, parse_fit_model};
use numpy::{
    PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1, PyUntypedArrayMethods,
};
use oxidizemath::error::{Error, LinalgError};
use oxidizemath::solvers::{
    fft_1d_inplace_f64, fit_curve_f64, integrate_linear_ode_rk4_f64, solve_cholesky_f64,
    solve_lu_f32, solve_lu_f64, solve_qr_least_squares_f64, step_crank_nicolson_1d_f64,
};
use pyo3::exceptions::PyMemoryError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn try_alloc_vec<T: Clone>(len: usize, value: T, name: &str) -> PyResult<Vec<T>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| {
        PyMemoryError::new_err(format!(
            "failed to allocate buffer '{name}' of length {len}"
        ))
    })?;
    buf.resize(len, value);
    Ok(buf)
}

fn borrow_1d_f64<'a>(
    py: Python<'_>,
    arr: &'a PyReadonlyArray1<'_, f64>,
    name: &str,
) -> PyResult<&'a [f64]> {
    if !arr.is_c_contiguous() {
        return Err(validation_py_err(
            py,
            "PY-001",
            &format!("array '{name}' must be C-contiguous for zero-copy borrowing"),
        ));
    }
    arr.as_slice().map_err(|_| {
        validation_py_err(
            py,
            "PY-001",
            &format!("array '{name}' must be C-contiguous for zero-copy borrowing"),
        )
    })
}

fn borrow_2d_f64<'a>(
    py: Python<'_>,
    arr: &'a PyReadonlyArray2<'_, f64>,
    name: &str,
) -> PyResult<(&'a [f64], usize, usize)> {
    if !arr.is_c_contiguous() {
        return Err(validation_py_err(
            py,
            "PY-001",
            &format!("2D array '{name}' must be C-contiguous for zero-copy borrowing"),
        ));
    }
    let shape = arr.shape();
    let slice = arr.as_slice().map_err(|_| {
        validation_py_err(
            py,
            "PY-001",
            &format!("2D array '{name}' must be C-contiguous for zero-copy borrowing"),
        )
    })?;
    Ok((slice, shape[0], shape[1]))
}

fn borrow_1d_f32<'a>(
    py: Python<'_>,
    arr: &'a PyReadonlyArray1<'_, f32>,
    name: &str,
) -> PyResult<&'a [f32]> {
    if !arr.is_c_contiguous() {
        return Err(validation_py_err(
            py,
            "PY-001",
            &format!("array '{name}' must be C-contiguous for zero-copy borrowing"),
        ));
    }
    arr.as_slice().map_err(|_| {
        validation_py_err(
            py,
            "PY-001",
            &format!("array '{name}' must be C-contiguous for zero-copy borrowing"),
        )
    })
}

fn borrow_2d_f32<'a>(
    py: Python<'_>,
    arr: &'a PyReadonlyArray2<'_, f32>,
    name: &str,
) -> PyResult<(&'a [f32], usize, usize)> {
    if !arr.is_c_contiguous() {
        return Err(validation_py_err(
            py,
            "PY-001",
            &format!("2D array '{name}' must be C-contiguous for zero-copy borrowing"),
        ));
    }
    let shape = arr.shape();
    let slice = arr.as_slice().map_err(|_| {
        validation_py_err(
            py,
            "PY-001",
            &format!("2D array '{name}' must be C-contiguous for zero-copy borrowing"),
        )
    })?;
    Ok((slice, shape[0], shape[1]))
}

/// Solves $A x = b$ (`float64`) via LU decomposition, writing the solution into `out` in-place
/// with zero buffer copies and GIL release.
#[pyfunction]
pub fn lu_solve_into_f64<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    mut out: PyReadwriteArray1<'py, f64>,
) -> PyResult<()> {
    let (a_slice, rows, cols) = borrow_2d_f64(py, &a, "a")?;
    let b_slice = borrow_1d_f64(py, &b, "b")?;
    let x_slice = out.as_slice_mut().map_err(|_| {
        validation_py_err(
            py,
            "PY-001",
            "output array 'out' must be C-contiguous and writable",
        )
    })?;
    if rows != cols {
        return Err(validation_py_err(
            py,
            "PY-002",
            "matrix 'a' must be square for LU solve",
        ));
    }
    py.detach(|| solve_lu_f64(a_slice, b_slice, x_slice, rows))
        .map_err(|e| to_py_err(py, &e))
}

/// Solves $A x = b$ (`float64`) via LU decomposition, returning a newly allocated 1D NumPy array.
#[pyfunction]
pub fn lu_solve_f64<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (a_slice, rows, cols) = borrow_2d_f64(py, &a, "a")?;
    let b_slice = borrow_1d_f64(py, &b, "b")?;
    if rows != cols {
        return Err(validation_py_err(
            py,
            "PY-002",
            "matrix 'a' must be square for LU solve",
        ));
    }
    let mut x = try_alloc_vec(rows, 0.0_f64, "x")?;
    py.detach(|| solve_lu_f64(a_slice, b_slice, &mut x, rows))
        .map_err(|e| to_py_err(py, &e))?;
    Ok(PyArray1::from_vec(py, x))
}

/// Solves $A x = b$ (`float32`) via LU decomposition, writing the solution into `out` in-place.
#[pyfunction]
pub fn lu_solve_into_f32<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f32>,
    b: PyReadonlyArray1<'py, f32>,
    mut out: PyReadwriteArray1<'py, f32>,
) -> PyResult<()> {
    let (a_slice, rows, cols) = borrow_2d_f32(py, &a, "a")?;
    let b_slice = borrow_1d_f32(py, &b, "b")?;
    let x_slice = out.as_slice_mut().map_err(|_| {
        validation_py_err(
            py,
            "PY-001",
            "output array 'out' must be C-contiguous and writable",
        )
    })?;
    if rows != cols {
        return Err(validation_py_err(
            py,
            "PY-002",
            "matrix 'a' must be square for LU solve",
        ));
    }
    py.detach(|| solve_lu_f32(a_slice, b_slice, x_slice, rows))
        .map_err(|e| to_py_err(py, &e))
}

/// Solves $A x = b$ (`float32`) via LU decomposition, returning a newly allocated 1D NumPy array.
#[pyfunction]
pub fn lu_solve_f32<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f32>,
    b: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let (a_slice, rows, cols) = borrow_2d_f32(py, &a, "a")?;
    let b_slice = borrow_1d_f32(py, &b, "b")?;
    if rows != cols {
        return Err(validation_py_err(
            py,
            "PY-002",
            "matrix 'a' must be square for LU solve",
        ));
    }
    let mut x = try_alloc_vec(rows, 0.0_f32, "x")?;
    py.detach(|| solve_lu_f32(a_slice, b_slice, &mut x, rows))
        .map_err(|e| to_py_err(py, &e))?;
    Ok(PyArray1::from_vec(py, x))
}

/// Solves a symmetric positive-definite linear system $A x = b$ (`float64`) via Cholesky.
#[pyfunction]
pub fn cholesky_solve_f64<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let (a_slice, rows, cols) = borrow_2d_f64(py, &a, "a")?;
    let b_slice = borrow_1d_f64(py, &b, "b")?;
    if rows != cols {
        return Err(validation_py_err(
            py,
            "PY-002",
            "matrix 'a' must be square for Cholesky solve",
        ));
    }
    let mut x = try_alloc_vec(rows, 0.0_f64, "x")?;
    py.detach(|| solve_cholesky_f64(a_slice, b_slice, &mut x, rows))
        .map_err(|e| to_py_err(py, &e))?;
    Ok(PyArray1::from_vec(py, x))
}

/// Solves $\min_x \|A x - b\|_2$ (`float64`) via pivoted Householder QR, returning `(x, rank)`.
#[pyfunction]
pub fn qr_least_squares_f64<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, usize)> {
    let (a_slice, m, n) = borrow_2d_f64(py, &a, "a")?;
    let b_slice = borrow_1d_f64(py, &b, "b")?;
    if m == 0 || n == 0 || b_slice.len() != m {
        return Err(to_py_err(py, &Error::from(LinalgError::DimensionMismatch)));
    }
    let mut x = try_alloc_vec(n, 0.0_f64, "x")?;
    let rank = py
        .detach(|| solve_qr_least_squares_f64(a_slice, m, n, b_slice, &mut x))
        .map_err(|e| to_py_err(py, &e))?;
    Ok((PyArray1::from_vec(py, x), rank))
}

/// Fits a canonical curve model (`"linear"`, `"quadratic"`, `"exponential"`, etc.) to `(xs, ys)`.
#[pyfunction]
#[pyo3(signature = (xs, ys, model="linear", log_mode=false))]
pub fn fit_curve<'py>(
    py: Python<'py>,
    xs: PyReadonlyArray1<'py, f64>,
    ys: PyReadonlyArray1<'py, f64>,
    model: &str,
    log_mode: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let xs_slice = borrow_1d_f64(py, &xs, "xs")?;
    let ys_slice = borrow_1d_f64(py, &ys, "ys")?;
    let fit_model_enum = parse_fit_model(model).map_err(|e| to_py_err(py, &e))?;
    let fit = py
        .detach(|| fit_curve_f64(xs_slice, ys_slice, fit_model_enum, log_mode))
        .map_err(|e| to_py_err(py, &e))?;
    let dict = PyDict::new(py);
    dict.set_item("coeffs", PyArray1::from_slice(py, fit.coefficients()))?;
    dict.set_item("r_squared", fit.r_squared)?;
    dict.set_item("rmse", fit.rmse)?;
    dict.set_item("degree", fit.degree)?;
    dict.set_item("valid_points", fit.valid_points)?;
    Ok(dict)
}

/// Integrates $y' = A y + b$ in-place for `steps` RK4 steps of size `dt` with GIL detached.
#[pyfunction]
pub fn rk4_linear_inplace_f64<'py>(
    py: Python<'py>,
    a: PyReadonlyArray2<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    mut y: PyReadwriteArray1<'py, f64>,
    dt: f64,
    steps: usize,
) -> PyResult<f64> {
    let (a_slice, rows, cols) = borrow_2d_f64(py, &a, "a")?;
    let b_slice = borrow_1d_f64(py, &b, "b")?;
    let y_slice = y.as_slice_mut().map_err(|_| {
        validation_py_err(
            py,
            "PY-001",
            "state array 'y' must be C-contiguous and writable",
        )
    })?;
    if rows != cols {
        return Err(validation_py_err(
            py,
            "PY-002",
            "matrix 'a' must be square for RK4 linear ODE",
        ));
    }
    py.detach(|| integrate_linear_ode_rk4_f64(a_slice, b_slice, y_slice, rows, 0.0, dt, steps))
        .map_err(|e| to_py_err(py, &e))
}

/// Advances a 1D parabolic diffusion field $u_t = D u_{xx}$ in-place via Crank-Nicolson.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (u, dx, diffusivity, dt, steps=1, bc="periodic", dirichlet_value=0.0))]
pub fn crank_nicolson_1d_inplace_f64<'py>(
    py: Python<'py>,
    mut u: PyReadwriteArray1<'py, f64>,
    dx: f64,
    diffusivity: f64,
    dt: f64,
    steps: usize,
    bc: &str,
    dirichlet_value: f64,
) -> PyResult<()> {
    let u_slice = u.as_slice_mut().map_err(|_| {
        validation_py_err(
            py,
            "PY-001",
            "field array 'u' must be C-contiguous and writable",
        )
    })?;
    let bc_enum = parse_boundary_condition(bc, dirichlet_value).map_err(|e| to_py_err(py, &e))?;
    py.detach(|| step_crank_nicolson_1d_f64(u_slice, dx, diffusivity, dt, steps, bc_enum))
        .map_err(|e| to_py_err(py, &e))
}

/// Executes an in-place radix-2 1D FFT on an interleaved `[re, im, ...]` `float64` NumPy array.
#[pyfunction]
#[pyo3(signature = (interleaved, inverse=false))]
pub fn fft_1d_inplace<'py>(
    py: Python<'py>,
    mut interleaved: PyReadwriteArray1<'py, f64>,
    inverse: bool,
) -> PyResult<()> {
    let slice = interleaved.as_slice_mut().map_err(|_| {
        validation_py_err(
            py,
            "PY-001",
            "FFT buffer 'interleaved' must be C-contiguous and writable",
        )
    })?;
    py.detach(|| fft_1d_inplace_f64(slice, inverse))
        .map_err(|e| to_py_err(py, &e))
}

/// Registers all solver functions on the `_oxidize_py` module.
pub fn register_functions(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(lu_solve_f64, m)?)?;
    m.add_function(wrap_pyfunction!(lu_solve_into_f64, m)?)?;
    m.add_function(wrap_pyfunction!(lu_solve_f32, m)?)?;
    m.add_function(wrap_pyfunction!(lu_solve_into_f32, m)?)?;
    m.add_function(wrap_pyfunction!(cholesky_solve_f64, m)?)?;
    m.add_function(wrap_pyfunction!(qr_least_squares_f64, m)?)?;
    m.add_function(wrap_pyfunction!(fit_curve, m)?)?;
    m.add_function(wrap_pyfunction!(rk4_linear_inplace_f64, m)?)?;
    m.add_function(wrap_pyfunction!(crank_nicolson_1d_inplace_f64, m)?)?;
    m.add_function(wrap_pyfunction!(fft_1d_inplace, m)?)?;
    Ok(())
}
