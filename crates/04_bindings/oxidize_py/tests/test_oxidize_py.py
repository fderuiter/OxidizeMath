"""Integration tests for zero-copy NumPy borrowing, GIL release, and diagnostic exceptions."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import oxidize_py
import pytest


def test_lu_solve_f64_and_f32_zero_copy_inplace() -> None:
    a64 = np.array([[2.0, 1.0], [5.0, 3.0]], dtype=np.float64)
    b64 = np.array([3.0, 8.0], dtype=np.float64)
    out64 = np.zeros(2, dtype=np.float64)
    ptr_before = out64.ctypes.data

    oxidize_py.lu_solve_into_f64(a64, b64, out64)
    assert out64.ctypes.data == ptr_before
    np.testing.assert_allclose(out64, [1.0, 1.0], atol=1e-12)

    sol64 = oxidize_py.lu_solve_f64(a64, b64)
    np.testing.assert_allclose(sol64, [1.0, 1.0], atol=1e-12)

    a32 = np.array([[2.0, 1.0], [5.0, 3.0]], dtype=np.float32)
    b32 = np.array([3.0, 8.0], dtype=np.float32)
    out32 = np.zeros(2, dtype=np.float32)
    ptr32_before = out32.ctypes.data

    oxidize_py.lu_solve_into_f32(a32, b32, out32)
    assert out32.ctypes.data == ptr32_before
    np.testing.assert_allclose(out32, [1.0, 1.0], atol=1e-5)

    sol32 = oxidize_py.lu_solve_f32(a32, b32)
    np.testing.assert_allclose(sol32, [1.0, 1.0], atol=1e-5)


def test_non_contiguous_array_rejected_without_copy() -> None:
    a_non_contig = np.asfortranarray(np.array([[2.0, 1.0], [5.0, 3.0]], dtype=np.float64))
    b = np.array([3.0, 8.0], dtype=np.float64)
    with pytest.raises(oxidize_py.DomainValidationError) as exc_info:
        oxidize_py.lu_solve_f64(a_non_contig, b)
    err = exc_info.value
    assert err.error_type == "DomainValidationError"
    assert err.severity == "ERROR"
    assert err.metadata.get("code") == "PY-001"


def test_cholesky_qr_curve_fit_ode_and_pde() -> None:
    spd = np.array([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64)
    b = np.array([1.0, 2.0], dtype=np.float64)
    x_chol = oxidize_py.cholesky_solve_f64(spd, b)
    np.testing.assert_allclose(spd @ x_chol, b, atol=1e-12)

    a_tall = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]], dtype=np.float64)
    b_tall = np.array([1.0, 3.0, 5.0], dtype=np.float64)
    x_qr, rank = oxidize_py.qr_least_squares_f64(a_tall, b_tall)
    assert rank == 2
    np.testing.assert_allclose(x_qr, [1.0, 2.0], atol=1e-12)

    xs = np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    ys = np.array([1.0, 3.0, 5.0, 7.0], dtype=np.float64)
    fit = oxidize_py.fit_curve(xs, ys, model="linear")
    assert fit["r_squared"] > 0.999999
    assert fit["degree"] == 1
    np.testing.assert_allclose(fit["coeffs"], [1.0, 2.0], atol=1e-12)

    ode_a = np.array([[-1.0]], dtype=np.float64)
    ode_b = np.array([0.0], dtype=np.float64)
    ode_y = np.array([1.0], dtype=np.float64)
    y_ptr = ode_y.ctypes.data
    t_end = oxidize_py.rk4_linear_inplace_f64(ode_a, ode_b, ode_y, 0.01, 100)
    assert ode_y.ctypes.data == y_ptr
    assert abs(t_end - 1.0) < 1e-12
    assert abs(ode_y[0] - math.exp(-1.0)) < 1e-8

    n = 32
    dx = 2.0 * math.pi / n
    u = np.sin(np.arange(n, dtype=np.float64) * dx)
    u_ptr = u.ctypes.data
    oxidize_py.crank_nicolson_1d_inplace_f64(u, dx, 0.1, 0.05, steps=1, bc="periodic")
    assert u.ctypes.data == u_ptr
    assert abs(u[8] - math.exp(-0.005)) < 1e-3

    buf = np.array([1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0], dtype=np.float64)
    oxidize_py.fft_1d_inplace(buf, inverse=False)
    oxidize_py.fft_1d_inplace(buf, inverse=True)
    np.testing.assert_allclose(buf, [1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0], atol=1e-12)


def test_structured_diagnostic_metadata_on_domain_errors() -> None:
    singular = np.array([[1.0, 2.0], [2.0, 4.0]], dtype=np.float64)
    b = np.array([1.0, 2.0], dtype=np.float64)
    with pytest.raises(oxidize_py.LinalgError) as exc_info:
        oxidize_py.lu_solve_f64(singular, b)
    err = exc_info.value
    assert isinstance(err, oxidize_py.OxidizeMathError)
    assert err.severity == "ERROR"
    assert isinstance(err.metadata, dict)
    assert len(err.metadata) > 0

    with pytest.raises(oxidize_py.PdeError) as pde_exc:
        oxidize_py.crank_nicolson_1d_inplace_f64(np.array([1.0], dtype=np.float64), 0.1, 0.1, 0.01)
    assert pde_exc.value.severity == "ERROR"
    assert len(pde_exc.value.metadata) > 0


def test_gil_release_across_worker_threads() -> None:
    n = 64
    rng = np.random.default_rng(42)
    base = rng.standard_normal((n, n))
    spd = np.ascontiguousarray(base.T @ base + np.eye(n) * 10.0, dtype=np.float64)
    rhs = np.ascontiguousarray(rng.standard_normal(n), dtype=np.float64)

    def worker(_idx: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float64)
        for _ in range(15):
            oxidize_py.lu_solve_into_f64(spd, rhs, out)
        return out

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, range(8)))

    for sol in results:
        np.testing.assert_allclose(spd @ sol, rhs, atol=1e-9)


def test_crank_nicolson_nonzero_and_nonfinite_dirichlet() -> None:
    u = np.zeros(11, dtype=np.float64)
    oxidize_py.crank_nicolson_1d_inplace_f64(
        u, 0.1, 0.5, 0.1, steps=200, bc="dirichlet", dirichlet_value=25.0
    )
    assert abs(u[5] - 25.0) < 1e-3

    with pytest.raises(oxidize_py.PdeError):
        oxidize_py.crank_nicolson_1d_inplace_f64(
            np.zeros(11, dtype=np.float64),
            0.1,
            0.5,
            0.05,
            steps=1,
            bc="dirichlet",
            dirichlet_value=float("nan"),
        )

    with pytest.raises(oxidize_py.PdeError):
        oxidize_py.crank_nicolson_1d_inplace_f64(
            np.zeros(11, dtype=np.float64),
            0.1,
            0.5,
            0.05,
            steps=1,
            bc="dirichlet",
            dirichlet_value=float("inf"),
        )
