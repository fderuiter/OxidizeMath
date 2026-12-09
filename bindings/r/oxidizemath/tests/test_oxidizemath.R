library(oxidizemath)

stopifnot(nzchar(oxidize_ffi_version()))

a <- matrix(c(2, 5, 1, 3), nrow = 2)
b <- c(3, 8)
x <- oxidize_lu_solve(a, b)
stopifnot(all(abs(x - c(1, 1)) < 1e-12))

spd <- matrix(c(4, 1, 1, 3), nrow = 2)
b_spd <- c(1, 2)
x_chol <- oxidize_cholesky_solve(spd, b_spd)
stopifnot(all(abs(as.vector(spd %*% x_chol) - b_spd) < 1e-12))

fit <- oxidize_fit_curve(c(0, 1, 2, 3), c(1, 3, 5, 7))
stopifnot(fit$r_squared > 0.999999)

y_end <- oxidize_rk4_linear(matrix(-1, nrow = 1), c(0), c(1), 0.01, 100L)
stopifnot(abs(y_end[1] - exp(-1)) < 1e-8)

singular <- matrix(c(1, 2, 2, 4), nrow = 2)
err_caught <- tryCatch({
  oxidize_lu_solve(singular, b)
  FALSE
}, error = function(e) TRUE)
stopifnot(err_caught)
