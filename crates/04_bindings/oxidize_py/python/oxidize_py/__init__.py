"""Zero-copy PyO3 and NumPy bindings for OxidizeMath verified numerical solvers."""

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from oxidize_py._oxidize_py import (
    DiffeqError,
    DomainValidationError,
    GraphError,
    LinalgError,
    OptError,
    OxidizeMathError,
    PdeError,
    __version__,
    cholesky_solve_f64,
    crank_nicolson_1d_inplace_f64,
    fft_1d_inplace,
    fit_curve,
    graph_bellman_ford,
    graph_bipartite_matching,
    graph_brandes_betweenness,
    graph_dijkstra,
    graph_dinic_max_flow,
    graph_pagerank,
    graph_tarjan_scc,
    lu_solve_f32,
    lu_solve_f64,
    lu_solve_into_f32,
    lu_solve_into_f64,
    qr_least_squares_f64,
    rk4_linear_inplace_f64,
)


class CurveFitResult(TypedDict):
    """Typed dictionary returned by `fit_curve`."""

    coeffs: NDArray[np.float64]
    r_squared: float
    rmse: float
    degree: int
    valid_points: int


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
]
