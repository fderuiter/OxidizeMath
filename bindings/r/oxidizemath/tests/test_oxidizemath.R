library(oxidizemath)

stopifnot(nzchar(oxidize_ffi_version()))

a <- matrix(c(2, 5, 1, 3), nrow = 2)
b <- c(3, 8)
x <- oxidize_lu_solve(a, b)
stopifnot(all(abs(x - c(1, 1)) < 1e-12))

x32 <- oxidize_lu_solve_f32(a, b)
stopifnot(all(abs(x32 - c(1, 1)) < 1e-5))

spd <- matrix(c(4, 1, 1, 3), nrow = 2)
b_spd <- c(1, 2)
x_chol <- oxidize_cholesky_solve(spd, b_spd)
stopifnot(all(abs(as.vector(spd %*% x_chol) - b_spd) < 1e-12))

a_tall <- matrix(c(1, 1, 1, 0, 1, 2), nrow = 3, ncol = 2)
b_tall <- c(1, 3, 5)
qr_res <- oxidize_qr_least_squares(a_tall, b_tall)
stopifnot(qr_res$rank == 2L)
stopifnot(all(abs(qr_res$x - c(1, 2)) < 1e-12))

fit <- oxidize_fit_curve(c(0, 1, 2, 3), c(1, 3, 5, 7))
stopifnot(fit$r_squared > 0.999999)
stopifnot(fit$degree == 1L)
stopifnot(fit$valid_points == 4L)
stopifnot(all(abs(fit$coeffs - c(1, 2)) < 1e-12))

y_end <- oxidize_rk4_linear(matrix(-1, nrow = 1), c(0), c(1), 0.01, 100L)
stopifnot(abs(y_end[1] - exp(-1)) < 1e-8)

n <- 16L
dx <- 2.0 * pi / n
u0 <- sin((0:(n - 1L)) * dx)
u1 <- oxidize_crank_nicolson_1d(u0, dx, 0.1, 0.05, steps = 1L, bc = 0L)
stopifnot(abs(u1[5] - exp(-0.005)) < 2e-2)

fft_in <- c(1, 0, 2, 0, 3, 0, 4, 0)
fft_fwd <- oxidize_fft_1d_inplace(fft_in, inverse = FALSE)
fft_inv <- oxidize_fft_1d_inplace(fft_fwd, inverse = TRUE)
stopifnot(all(abs(fft_inv - fft_in) < 1e-12))

singular <- matrix(c(1, 2, 2, 4), nrow = 2)
err_caught <- tryCatch({
  oxidize_lu_solve(singular, b)
  FALSE
}, error = function(e) TRUE)
stopifnot(err_caught)
