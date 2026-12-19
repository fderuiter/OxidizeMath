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
]

class OxidizeMathError(Exception):
    error_type: str
    severity: str
    metadata: dict[str, str]

class LinalgError(OxidizeMathError): ...
class OptError(OxidizeMathError): ...
class DiffeqError(OxidizeMathError): ...
class PdeError(OxidizeMathError): ...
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
