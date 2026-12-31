from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

__version__: str
__all__ = [
    "__version__",
    "OxidizeMathError",
    "LinalgError",
    "OptError",
    "DiffeqError",
    "PdeError",
    "GraphError",
    "DomainValidationError",
    "CurveFitResult",
    "lu_solve_f64",
    "lu_solve_into_f64",
    "lu_solve_f32",
    "lu_solve_into_f32",
    "cholesky_solve_f64",
    "qr_least_squares_f64",
    "fit_curve",
    "rk4_linear_inplace_f64",
    "crank_nicolson_1d_inplace_f64",
    "fft_1d_inplace",
    "graph_dijkstra",
    "graph_bellman_ford",
    "graph_dinic_max_flow",
    "graph_bipartite_matching",
    "graph_tarjan_scc",
    "graph_brandes_betweenness",
    "graph_pagerank",
    "escape_csv_field",
    "export_table_csv",
    "export_table_json",
    "emit_domain_coloring_wgsl",
    "emit_fractal_wgsl",
    "emit_pde_compute_wgsl",
    "synthesize_sine_wav",
    "calibrate_battery_csv",
    "calibrate_loss_triangle",
    "parse_survival_cohorts",
    "calibrate_win_ratio_cohort",
    "calibrate_portfolio_returns",
    "parse_glicko2_match_log",
]

class OxidizeMathError(Exception):
    error_type: str
    severity: str
    metadata: dict[str, str]

class LinalgError(OxidizeMathError): ...
class OptError(OxidizeMathError): ...
class DiffeqError(OxidizeMathError): ...
class PdeError(OxidizeMathError): ...
class GraphError(OxidizeMathError): ...
class DomainValidationError(OxidizeMathError): ...

class CurveFitResult(TypedDict):
    coeffs: NDArray[np.float64]
    r_squared: float
    rmse: float
    degree: int
    valid_points: int

def lu_solve_f64(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]: ...
def lu_solve_into_f64(
    a: NDArray[np.float64], b: NDArray[np.float64], out: NDArray[np.float64]
) -> None: ...
def lu_solve_f32(a: NDArray[np.float32], b: NDArray[np.float32]) -> NDArray[np.float32]: ...
def lu_solve_into_f32(
    a: NDArray[np.float32], b: NDArray[np.float32], out: NDArray[np.float32]
) -> None: ...
def cholesky_solve_f64(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]: ...
def qr_least_squares_f64(
    a: NDArray[np.float64], b: NDArray[np.float64]
) -> tuple[NDArray[np.float64], int]: ...
def fit_curve(
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    model: str = "linear",
    log_mode: bool = False,
) -> CurveFitResult: ...
def rk4_linear_inplace_f64(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    y: NDArray[np.float64],
    dt: float,
    steps: int,
) -> float: ...
def crank_nicolson_1d_inplace_f64(
    u: NDArray[np.float64],
    dx: float,
    diffusivity: float,
    dt: float,
    steps: int = 1,
    bc: str = "periodic",
    dirichlet_value: float = 0.0,
) -> None: ...
def fft_1d_inplace(interleaved: NDArray[np.float64], inverse: bool = False) -> None: ...
def graph_dijkstra(
    num_nodes: int,
    row_ptr: NDArray[np.uintp],
    col_ind: NDArray[np.uintp],
    weights: NDArray[np.float64],
    source: int,
) -> tuple[NDArray[np.float64], NDArray[np.uintp]]: ...
def graph_bellman_ford(
    num_nodes: int,
    row_ptr: NDArray[np.uintp],
    col_ind: NDArray[np.uintp],
    weights: NDArray[np.float64],
    source: int,
) -> tuple[NDArray[np.float64], NDArray[np.uintp]]: ...
def graph_dinic_max_flow(
    num_nodes: int,
    row_ptr: NDArray[np.uintp],
    col_ind: NDArray[np.uintp],
    capacities: NDArray[np.float64],
    source: int,
    sink: int,
) -> float: ...
def graph_bipartite_matching(
    n_left: int,
    n_right: int,
    row_ptr: NDArray[np.uintp],
    col_ind: NDArray[np.uintp],
) -> tuple[int, NDArray[np.uintp], NDArray[np.uintp]]: ...
def graph_tarjan_scc(
    num_nodes: int,
    row_ptr: NDArray[np.uintp],
    col_ind: NDArray[np.uintp],
) -> tuple[int, NDArray[np.uintp]]: ...
def graph_brandes_betweenness(
    num_nodes: int,
    row_ptr: NDArray[np.uintp],
    col_ind: NDArray[np.uintp],
    undirected: bool = False,
    normalized: bool = False,
) -> NDArray[np.float64]: ...
def graph_pagerank(
    num_nodes: int,
    row_ptr: NDArray[np.uintp],
    col_ind: NDArray[np.uintp],
    damping: float = 0.85,
    tol: float = 1e-9,
    max_iters: int = 200,
) -> tuple[NDArray[np.float64], int, bool]: ...
def escape_csv_field(field: str) -> str: ...
def export_table_csv(name: str, headers: list[str], rows: list[list[float]]) -> str: ...
def export_table_json(name: str, headers: list[str], rows: list[list[float]]) -> str: ...
def emit_domain_coloring_wgsl(expr: str) -> str: ...
def emit_fractal_wgsl(expr: str, julia: bool = False) -> str: ...
def emit_pde_compute_wgsl(
    nx: int, ny: int, dt: float, d_u: float, d_v: float, feed: float, kill: float
) -> str: ...
def synthesize_sine_wav(
    freq_hz: float, samples: int = 22050, sample_rate: int = 44100
) -> bytes: ...
def calibrate_battery_csv(
    csv_payload: str, dod_percent: float = 60.0
) -> dict[str, int | float]: ...
def calibrate_loss_triangle(filename: str, payload: str) -> dict[str, int | float]: ...
def parse_survival_cohorts(csv_payload: str) -> dict[str, int | dict[str, int]]: ...
def calibrate_win_ratio_cohort(
    filename: str, payload: str, alpha: float = 0.05
) -> dict[str, int | float]: ...
def calibrate_portfolio_returns(
    filename: str, payload: str, periods_per_year: float = 252.0
) -> dict[str, int | float | list[str] | list[float]]: ...
def parse_glicko2_match_log(payload: str) -> dict[str, int]: ...
