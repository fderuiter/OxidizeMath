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


def test_csr_graph_solvers_and_graph_error() -> None:
    rp = np.array([0, 2, 3, 3], dtype=np.uintp)
    ci = np.array([1, 2, 2], dtype=np.uintp)
    w = np.array([1.5, 5.0, 2.0], dtype=np.float64)
    dist, parent = oxidize_py.graph_dijkstra(3, rp, ci, w, 0)
    np.testing.assert_allclose(dist, [0.0, 1.5, 3.5], atol=1e-12)
    assert int(parent[2]) == 1

    dist_bf, _ = oxidize_py.graph_bellman_ford(3, rp, ci, w, 0)
    np.testing.assert_allclose(dist_bf, [0.0, 1.5, 3.5], atol=1e-12)

    f_rp = np.array([0, 2, 4, 5, 5], dtype=np.uintp)
    f_ci = np.array([1, 2, 2, 3, 3], dtype=np.uintp)
    f_cap = np.array([3.0, 2.0, 1.0, 2.0, 3.0], dtype=np.float64)
    assert abs(oxidize_py.graph_dinic_max_flow(4, f_rp, f_ci, f_cap, 0, 3) - 5.0) < 1e-12

    b_rp = np.array([0, 2, 3], dtype=np.uintp)
    b_ci = np.array([0, 1, 0], dtype=np.uintp)
    card, ml, mr = oxidize_py.graph_bipartite_matching(2, 2, b_rp, b_ci)
    assert card == 2
    assert len(ml) == 2 and len(mr) == 2

    s_rp = np.array([0, 1, 3, 3], dtype=np.uintp)
    s_ci = np.array([1, 0, 2], dtype=np.uintp)
    n_scc, comp = oxidize_py.graph_tarjan_scc(3, s_rp, s_ci)
    assert n_scc == 2
    assert comp[0] == comp[1] and comp[0] != comp[2]

    p_rp = np.array([0, 1, 3, 4], dtype=np.uintp)
    p_ci = np.array([1, 0, 2, 1], dtype=np.uintp)
    bc = oxidize_py.graph_brandes_betweenness(3, p_rp, p_ci, undirected=True, normalized=False)
    np.testing.assert_allclose(bc, [0.0, 1.0, 0.0], atol=1e-12)

    c_rp = np.array([0, 1, 2, 3], dtype=np.uintp)
    c_ci = np.array([1, 2, 0], dtype=np.uintp)
    ranks, iters, converged = oxidize_py.graph_pagerank(3, c_rp, c_ci)
    assert converged and iters >= 1
    np.testing.assert_allclose(ranks, [1.0 / 3.0] * 3, atol=1e-6)

    with pytest.raises(oxidize_py.GraphError) as g_exc:
        oxidize_py.graph_dijkstra(3, rp, ci, np.array([-1.0, 5.0, 2.0], dtype=np.float64), 0)
    assert isinstance(g_exc.value, oxidize_py.OxidizeMathError)
    assert g_exc.value.severity == "ERROR"


def test_calibrators_survival_win_ratio_portfolio_and_validation_metadata() -> None:
    surv_csv = (
        "arm,time,event\n"
        "treatment,10.0,1\n"
        "treatment,14.0,0\n"
        "control,5.0,1\n"
        "control,8.0,1\n"
    )
    surv = oxidize_py.parse_survival_cohorts(surv_csv)
    assert surv["arm_count"] == 2
    assert surv["total_subjects"] == 4
    assert surv["single_arm_n"] == 4
    assert surv["arms"] == {"Treatment": 2, "Control": 2}

    wr_csv = (
        "arm,fatal_time,fatal_event,nonfatal_time,nonfatal_event\n"
        "treatment,120.0,0,120.0,0\n"
        "treatment,110.0,0,110.0,0\n"
        "control,60.0,1,55.0,1\n"
        "control,70.0,1,65.0,1\n"
    )
    wr = oxidize_py.calibrate_win_ratio_cohort("wr.csv", wr_csv)
    assert wr["treatment_n"] == 2
    assert wr["control_n"] == 2
    assert wr["net_benefit"] > 0.0

    ret_csv = (
        "date,SPY,TLT\n"
        "2026-01-01,0.01,-0.005\n"
        "2026-01-02,-0.02,0.01\n"
        "2026-01-03,0.015,-0.002\n"
        "2026-01-04,0.005,0.003\n"
    )
    port = oxidize_py.calibrate_portfolio_returns("returns.csv", ret_csv, periods_per_year=252.0)
    assert port["observations"] == 4
    assert port["asset_count"] == 2
    assert port["assets"] == ["SPY", "TLT"]
    assert isinstance(port["mu"], list) and len(port["mu"]) == 2
    assert isinstance(port["sigma"], list) and len(port["sigma"]) == 2
    assert isinstance(port["marginal_u"], list) and len(port["marginal_u"]) == 2
    assert isinstance(port["corr_upper"], list) and len(port["corr_upper"]) == 1
    assert isinstance(port["mean_rho"], float) and math.isfinite(port["mean_rho"])

    for bad_freq in (0.0, -12.0, float("nan"), float("inf")):
        with pytest.raises(oxidize_py.DomainValidationError) as exc_info:
            oxidize_py.calibrate_portfolio_returns(
                "returns.csv", ret_csv, periods_per_year=bad_freq
            )
        err = exc_info.value
        assert err.error_type == "DomainValidationError"
        assert err.severity == "ERROR"
        assert err.metadata.get("code") == "FIN-FREQ"

    with pytest.raises(oxidize_py.DomainValidationError) as bat_exc:
        oxidize_py.calibrate_battery_csv("cycles,soh\n0,1.0\n")
    assert bat_exc.value.error_type == "DomainValidationError"
    assert bat_exc.value.severity == "ERROR"
    assert bat_exc.value.metadata.get("code") == "BAT-CSV"

    bat_valid_csv = "cycles,soh\n0,1.0\n250,0.94\n500,0.89\n1000,0.82\n1500,0.76\n"
    for bad_dod in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(oxidize_py.DomainValidationError) as dod_exc:
            oxidize_py.calibrate_battery_csv(bat_valid_csv, dod_percent=bad_dod)
        assert dod_exc.value.error_type == "DomainValidationError"
        assert dod_exc.value.severity == "ERROR"
        assert dod_exc.value.metadata.get("code") == "BAT-DOD"

    wav_bytes = oxidize_py.synthesize_sine_wav(440.0, samples=128, sample_rate=44100)
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"
    for bad_wav_freq in (0.0, -440.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(oxidize_py.DomainValidationError) as wav_exc:
            oxidize_py.synthesize_sine_wav(bad_wav_freq, samples=128, sample_rate=44100)
        assert wav_exc.value.error_type == "DomainValidationError"
        assert wav_exc.value.severity == "ERROR"
        assert wav_exc.value.metadata.get("code") == "AUD-FREQ"


def test_csr_graph_boundary_overflow_and_vertex_cap() -> None:
    empty_u = np.array([], dtype=np.uintp)
    max_usize = int(np.iinfo(np.uintp).max)
    with pytest.raises(oxidize_py.GraphError) as max_exc:
        oxidize_py.graph_tarjan_scc(max_usize, empty_u, empty_u)
    assert isinstance(max_exc.value, oxidize_py.OxidizeMathError)
    assert max_exc.value.severity == "ERROR"

    rp = np.array([0, 0], dtype=np.uintp)
    with pytest.raises(oxidize_py.DomainValidationError) as cap_exc:
        oxidize_py.graph_bipartite_matching(1, 10**9, rp, empty_u)
    assert cap_exc.value.error_type == "DomainValidationError"
    assert cap_exc.value.severity == "ERROR"
    assert cap_exc.value.metadata.get("code") == "PY-002"


def test_qr_least_squares_zero_dim_and_mismatch_rejected_before_alloc() -> None:
    a_zero_rows = np.empty((0, 10**12), dtype=np.float64)
    b_empty = np.empty(0, dtype=np.float64)
    with pytest.raises(oxidize_py.LinalgError) as zero_rows_exc:
        oxidize_py.qr_least_squares_f64(a_zero_rows, b_empty)
    assert isinstance(zero_rows_exc.value, oxidize_py.OxidizeMathError)
    assert zero_rows_exc.value.severity == "ERROR"

    a_zero_cols = np.empty((2, 0), dtype=np.float64)
    b_two = np.zeros(2, dtype=np.float64)
    with pytest.raises(oxidize_py.LinalgError):
        oxidize_py.qr_least_squares_f64(a_zero_cols, b_two)

    a_tall = np.ones((3, 2), dtype=np.float64)
    with pytest.raises(oxidize_py.LinalgError):
        oxidize_py.qr_least_squares_f64(a_tall, b_two)

