oxidize_ffi_version <- function() {
  .Call(r_oxidize_ffi_version)
}

oxidize_lu_solve <- function(a, b) {
  n <- nrow(a)
  a_row_major <- as.double(t(a))
  .Call(r_oxidize_lu_solve, a_row_major, as.double(b), as.integer(n))
}

oxidize_lu_solve_f32 <- function(a, b) {
  n <- nrow(a)
  a_row_major <- as.double(t(a))
  .Call(r_oxidize_lu_solve_f32, a_row_major, as.double(b), as.integer(n))
}

oxidize_cholesky_solve <- function(a, b) {
  n <- nrow(a)
  a_row_major <- as.double(t(a))
  .Call(r_oxidize_cholesky_solve, a_row_major, as.double(b), as.integer(n))
}

oxidize_qr_least_squares <- function(a, b) {
  m <- nrow(a)
  n <- ncol(a)
  a_row_major <- as.double(t(a))
  .Call(r_oxidize_qr_least_squares, a_row_major, as.integer(m), as.integer(n), as.double(b))
}

oxidize_fit_curve <- function(xs, ys, model = 0L, log_mode = FALSE) {
  .Call(r_oxidize_fit_curve, as.double(xs), as.double(ys), as.integer(model), as.logical(log_mode))
}

oxidize_rk4_linear <- function(a, b, y, dt, steps) {
  a_row_major <- as.double(t(a))
  .Call(r_oxidize_rk4_linear, a_row_major, as.double(b), as.double(y), as.double(dt), as.integer(steps))
}

oxidize_crank_nicolson_1d <- function(u, dx, diffusivity, dt, steps = 1L, bc = 0L, dirichlet_value = 0.0) {
  .Call(
    r_oxidize_crank_nicolson_1d,
    as.double(u),
    as.double(dx),
    as.double(diffusivity),
    as.double(dt),
    as.integer(steps),
    as.integer(bc),
    as.double(dirichlet_value)
  )
}

oxidize_fft_1d_inplace <- function(interleaved, inverse = FALSE) {
  .Call(r_oxidize_fft_1d_inplace, as.double(interleaved), as.logical(inverse))
}
