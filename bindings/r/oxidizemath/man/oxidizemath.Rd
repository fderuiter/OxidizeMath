\name{oxidizemath}
\alias{oxidize_ffi_version}
\alias{oxidize_lu_solve}
\alias{oxidize_cholesky_solve}
\alias{oxidize_fit_curve}
\alias{oxidize_rk4_linear}
\alias{oxidize_crank_nicolson_1d}
\title{OxidizeMath Verified Numerical Solvers}
\description{Thin R .Call bindings to liboxidize_ffi for LU, Cholesky, curve fitting, RK4 ODE, and Crank-Nicolson 1D PDE solvers.}
\usage{
oxidize_ffi_version()
oxidize_lu_solve(a, b)
oxidize_cholesky_solve(a, b)
oxidize_fit_curve(xs, ys, model = 0L, log_mode = FALSE)
oxidize_rk4_linear(a, b, y, dt, steps)
oxidize_crank_nicolson_1d(u, dx, diffusivity, dt, steps = 1L, bc = 0L, dirichlet_value = 0.0)
}
\arguments{
  \item{a}{Numeric square matrix.}
  \item{b}{Numeric right-hand-side vector.}
  \item{xs}{Numeric x coordinates.}
  \item{ys}{Numeric y coordinates.}
  \item{model}{Integer OxidizeFitModel tag.}
  \item{log_mode}{Logical flag for linearized log-space fitting.}
  \item{y}{Numeric initial state vector.}
  \item{u}{Numeric 1D field vector.}
  \item{dx}{Positive grid spacing.}
  \item{diffusivity}{Non-negative diffusion coefficient.}
  \item{dt}{Positive time step.}
  \item{steps}{Positive integer step count.}
  \item{bc}{Integer OxidizeBoundaryCondition tag.}
  \item{dirichlet_value}{Finite numeric boundary value used when bc selects Dirichlet.}
}
\value{Numeric solution vector or list of fit parameters.}
