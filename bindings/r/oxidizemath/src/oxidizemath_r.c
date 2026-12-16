#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <stdbool.h>
#include <stddef.h>
#include "oxidizemath.h"

static void check_oxidize_status(OxidizeStatus status, const OxidizeDiagnosticBuffer *diag) {
    if (status != OXIDIZE_STATUS_OK) {
        Rf_error("OxidizeMath error (status=%d, code=%s): %s",
                 (int)status, diag->code, diag->message);
    }
}

SEXP r_oxidize_ffi_version(void) {
    return Rf_mkString(oxidize_ffi_version());
}

SEXP r_oxidize_lu_solve(SEXP a_sexp, SEXP b_sexp, SEXP n_sexp) {
    int n = Rf_asInteger(n_sexp);
    if (n <= 0) {
        Rf_error("n must be positive");
    }
    SEXP a_real = PROTECT(Rf_coerceVector(a_sexp, REALSXP));
    SEXP b_real = PROTECT(Rf_coerceVector(b_sexp, REALSXP));
    SEXP x_real = PROTECT(Rf_allocVector(REALSXP, n));
    OxidizeDiagnosticBuffer diag;
    oxidize_diagnostic_clear(&diag);
    OxidizeSliceF64 a_view = {REAL(a_real), (size_t)XLENGTH(a_real)};
    OxidizeSliceF64 b_view = {REAL(b_real), (size_t)XLENGTH(b_real)};
    OxidizeMutSliceF64 x_view = {REAL(x_real), (size_t)n};
    OxidizeStatus st = oxidize_linalg_lu_solve_f64(a_view, b_view, x_view, (size_t)n, &diag);
    UNPROTECT(3);
    check_oxidize_status(st, &diag);
    return x_real;
}

SEXP r_oxidize_lu_solve_f32(SEXP a_sexp, SEXP b_sexp, SEXP n_sexp) {
    int n = Rf_asInteger(n_sexp);
    if (n <= 0) {
        Rf_error("n must be positive");
    }
    SEXP a_real = PROTECT(Rf_coerceVector(a_sexp, REALSXP));
    SEXP b_real = PROTECT(Rf_coerceVector(b_sexp, REALSXP));
    SEXP x_real = PROTECT(Rf_allocVector(REALSXP, n));
    size_t a_len = (size_t)XLENGTH(a_real);
    size_t b_len = (size_t)XLENGTH(b_real);
    float *a_f32 = a_len > 0 ? (float *)R_alloc(a_len, sizeof(float)) : NULL;
    float *b_f32 = b_len > 0 ? (float *)R_alloc(b_len, sizeof(float)) : NULL;
    float *x_f32 = (float *)R_alloc((size_t)n, sizeof(float));
    for (size_t i = 0; i < a_len; ++i) {
        a_f32[i] = (float)REAL(a_real)[i];
    }
    for (size_t i = 0; i < b_len; ++i) {
        b_f32[i] = (float)REAL(b_real)[i];
    }
    OxidizeDiagnosticBuffer diag;
    oxidize_diagnostic_clear(&diag);
    OxidizeSliceF32 a_view = {a_f32, a_len};
    OxidizeSliceF32 b_view = {b_f32, b_len};
    OxidizeMutSliceF32 x_view = {x_f32, (size_t)n};
    OxidizeStatus st = oxidize_linalg_lu_solve_f32(a_view, b_view, x_view, (size_t)n, &diag);
    if (st == OXIDIZE_STATUS_OK) {
        for (int i = 0; i < n; ++i) {
            REAL(x_real)[i] = (double)x_f32[i];
        }
    }
    UNPROTECT(3);
    check_oxidize_status(st, &diag);
    return x_real;
}

SEXP r_oxidize_cholesky_solve(SEXP a_sexp, SEXP b_sexp, SEXP n_sexp) {
    int n = Rf_asInteger(n_sexp);
    if (n <= 0) {
        Rf_error("n must be positive");
    }
    SEXP a_real = PROTECT(Rf_coerceVector(a_sexp, REALSXP));
    SEXP b_real = PROTECT(Rf_coerceVector(b_sexp, REALSXP));
    SEXP x_real = PROTECT(Rf_allocVector(REALSXP, n));
    OxidizeDiagnosticBuffer diag;
    oxidize_diagnostic_clear(&diag);
    OxidizeSliceF64 a_view = {REAL(a_real), (size_t)XLENGTH(a_real)};
    OxidizeSliceF64 b_view = {REAL(b_real), (size_t)XLENGTH(b_real)};
    OxidizeMutSliceF64 x_view = {REAL(x_real), (size_t)n};
    OxidizeStatus st = oxidize_linalg_cholesky_solve_f64(a_view, b_view, x_view, (size_t)n, &diag);
    UNPROTECT(3);
    check_oxidize_status(st, &diag);
    return x_real;
}

SEXP r_oxidize_qr_least_squares(SEXP a_sexp, SEXP m_sexp, SEXP n_sexp, SEXP b_sexp) {
    int m = Rf_asInteger(m_sexp);
    int n = Rf_asInteger(n_sexp);
    if (m <= 0 || n <= 0) {
        Rf_error("m and n must be positive");
    }
    SEXP a_real = PROTECT(Rf_coerceVector(a_sexp, REALSXP));
    SEXP b_real = PROTECT(Rf_coerceVector(b_sexp, REALSXP));
    SEXP x_real = PROTECT(Rf_allocVector(REALSXP, n));
    size_t rank = 0;
    OxidizeDiagnosticBuffer diag;
    oxidize_diagnostic_clear(&diag);
    OxidizeSliceF64 a_view = {REAL(a_real), (size_t)XLENGTH(a_real)};
    OxidizeSliceF64 b_view = {REAL(b_real), (size_t)XLENGTH(b_real)};
    OxidizeMutSliceF64 x_view = {REAL(x_real), (size_t)n};
    OxidizeStatus st = oxidize_linalg_qr_least_squares_f64(
        a_view, (size_t)m, (size_t)n, b_view, x_view, &rank, &diag);
    if (st != OXIDIZE_STATUS_OK) {
        UNPROTECT(3);
        check_oxidize_status(st, &diag);
    }
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 2));
    SEXP names = PROTECT(Rf_allocVector(STRSXP, 2));
    SET_VECTOR_ELT(out, 0, x_real);
    SET_VECTOR_ELT(out, 1, Rf_ScalarInteger((int)rank));
    SET_STRING_ELT(names, 0, Rf_mkChar("x"));
    SET_STRING_ELT(names, 1, Rf_mkChar("rank"));
    Rf_setAttrib(out, R_NamesSymbol, names);
    UNPROTECT(5);
    return out;
}

SEXP r_oxidize_fit_curve(SEXP xs_sexp, SEXP ys_sexp, SEXP model_sexp, SEXP log_mode_sexp) {
    int model = Rf_asInteger(model_sexp);
    if (model == NA_INTEGER || model < OXIDIZE_FIT_MODEL_LINEAR || model > OXIDIZE_FIT_MODEL_SINUSOIDAL) {
        Rf_error("model must be a valid non-NA OxidizeFitModel integer tag");
    }
    int log_mode_int = Rf_asLogical(log_mode_sexp);
    if (log_mode_int == NA_LOGICAL) {
        Rf_error("log_mode must not be NA");
    }
    bool log_mode = log_mode_int != 0;
    SEXP xs_real = PROTECT(Rf_coerceVector(xs_sexp, REALSXP));
    SEXP ys_real = PROTECT(Rf_coerceVector(ys_sexp, REALSXP));
    OxidizeFitResult fit_res;
    OxidizeDiagnosticBuffer diag;
    oxidize_diagnostic_clear(&diag);
    OxidizeSliceF64 xs_view = {REAL(xs_real), (size_t)XLENGTH(xs_real)};
    OxidizeSliceF64 ys_view = {REAL(ys_real), (size_t)XLENGTH(ys_real)};
    OxidizeStatus st = oxidize_opt_fit_model_f64(
        xs_view, ys_view, (int32_t)model, log_mode, &fit_res, &diag);
    if (st != OXIDIZE_STATUS_OK) {
        UNPROTECT(2);
        check_oxidize_status(st, &diag);
    }
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 5));
    SEXP names = PROTECT(Rf_allocVector(STRSXP, 5));
    SEXP coeffs = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)fit_res.coeff_len));
    for (size_t i = 0; i < fit_res.coeff_len; ++i) {
        REAL(coeffs)[i] = fit_res.coeffs[i];
    }
    SET_VECTOR_ELT(out, 0, coeffs);
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal(fit_res.r_squared));
    SET_VECTOR_ELT(out, 2, Rf_ScalarReal(fit_res.rmse));
    SET_VECTOR_ELT(out, 3, Rf_ScalarInteger((int)fit_res.degree));
    SET_VECTOR_ELT(out, 4, Rf_ScalarInteger((int)fit_res.valid_points));
    SET_STRING_ELT(names, 0, Rf_mkChar("coeffs"));
    SET_STRING_ELT(names, 1, Rf_mkChar("r_squared"));
    SET_STRING_ELT(names, 2, Rf_mkChar("rmse"));
    SET_STRING_ELT(names, 3, Rf_mkChar("degree"));
    SET_STRING_ELT(names, 4, Rf_mkChar("valid_points"));
    Rf_setAttrib(out, R_NamesSymbol, names);
    UNPROTECT(5);
    return out;
}

SEXP r_oxidize_rk4_linear(SEXP a_sexp, SEXP b_sexp, SEXP y_sexp, SEXP dt_sexp, SEXP steps_sexp) {
    double dt = Rf_asReal(dt_sexp);
    int steps = Rf_asInteger(steps_sexp);
    if (steps == NA_INTEGER || steps < 0) {
        Rf_error("steps must be a non-negative integer");
    }
    SEXP a_real = PROTECT(Rf_coerceVector(a_sexp, REALSXP));
    SEXP b_real = PROTECT(Rf_coerceVector(b_sexp, REALSXP));
    SEXP y_real = PROTECT(Rf_coerceVector(y_sexp, REALSXP));
    SEXP y_copy = PROTECT(Rf_duplicate(y_real));
    size_t dim = (size_t)XLENGTH(y_copy);
    OxidizeDiagnosticBuffer diag;
    oxidize_diagnostic_clear(&diag);
    OxidizeSliceF64 a_view = {REAL(a_real), (size_t)XLENGTH(a_real)};
    OxidizeSliceF64 b_view = {REAL(b_real), (size_t)XLENGTH(b_real)};
    OxidizeMutSliceF64 y_view = {REAL(y_copy), dim};
    OxidizeStatus st = oxidize_diffeq_rk4_linear_f64(
        a_view, b_view, y_view, dim, dt, (size_t)steps, &diag);
    UNPROTECT(4);
    check_oxidize_status(st, &diag);
    return y_copy;
}

SEXP r_oxidize_crank_nicolson_1d(
    SEXP u_sexp,
    SEXP dx_sexp,
    SEXP diff_sexp,
    SEXP dt_sexp,
    SEXP steps_sexp,
    SEXP bc_sexp,
    SEXP dirichlet_value_sexp
) {
    double dx = Rf_asReal(dx_sexp);
    double diff = Rf_asReal(diff_sexp);
    double dt = Rf_asReal(dt_sexp);
    int steps = Rf_asInteger(steps_sexp);
    int bc = Rf_asInteger(bc_sexp);
    double dirichlet_value = Rf_asReal(dirichlet_value_sexp);
    if (steps == NA_INTEGER || steps < 0) {
        Rf_error("steps must be a non-negative integer");
    }
    if (bc == NA_INTEGER || bc < OXIDIZE_BOUNDARY_CONDITION_PERIODIC || bc > OXIDIZE_BOUNDARY_CONDITION_DIRICHLET) {
        Rf_error("bc must be a valid non-NA OxidizeBoundaryCondition integer tag");
    }
    SEXP u_real = PROTECT(Rf_coerceVector(u_sexp, REALSXP));
    SEXP u_copy = PROTECT(Rf_duplicate(u_real));
    OxidizeDiagnosticBuffer diag;
    oxidize_diagnostic_clear(&diag);
    OxidizeMutSliceF64 u_view = {REAL(u_copy), (size_t)XLENGTH(u_copy)};
    OxidizeStatus st = oxidize_pde_crank_nicolson_1d_f64(
        u_view, dx, diff, dt, (size_t)steps, (int32_t)bc, dirichlet_value, &diag);
    UNPROTECT(2);
    check_oxidize_status(st, &diag);
    return u_copy;
}

SEXP r_oxidize_fft_1d_inplace(SEXP interleaved_sexp, SEXP inverse_sexp) {
    int inverse_int = Rf_asLogical(inverse_sexp);
    if (inverse_int == NA_LOGICAL) {
        Rf_error("inverse must not be NA");
    }
    bool inverse = inverse_int != 0;
    SEXP buf_real = PROTECT(Rf_coerceVector(interleaved_sexp, REALSXP));
    SEXP buf_copy = PROTECT(Rf_duplicate(buf_real));
    OxidizeDiagnosticBuffer diag;
    oxidize_diagnostic_clear(&diag);
    OxidizeMutSliceF64 buf_view = {REAL(buf_copy), (size_t)XLENGTH(buf_copy)};
    OxidizeStatus st = oxidize_pde_fft_1d_inplace_f64(buf_view, inverse, &diag);
    UNPROTECT(2);
    check_oxidize_status(st, &diag);
    return buf_copy;
}

static const R_CallMethodDef CallEntries[] = {
    {"r_oxidize_ffi_version", (DL_FUNC)&r_oxidize_ffi_version, 0},
    {"r_oxidize_lu_solve", (DL_FUNC)&r_oxidize_lu_solve, 3},
    {"r_oxidize_lu_solve_f32", (DL_FUNC)&r_oxidize_lu_solve_f32, 3},
    {"r_oxidize_cholesky_solve", (DL_FUNC)&r_oxidize_cholesky_solve, 3},
    {"r_oxidize_qr_least_squares", (DL_FUNC)&r_oxidize_qr_least_squares, 4},
    {"r_oxidize_fit_curve", (DL_FUNC)&r_oxidize_fit_curve, 4},
    {"r_oxidize_rk4_linear", (DL_FUNC)&r_oxidize_rk4_linear, 5},
    {"r_oxidize_crank_nicolson_1d", (DL_FUNC)&r_oxidize_crank_nicolson_1d, 7},
    {"r_oxidize_fft_1d_inplace", (DL_FUNC)&r_oxidize_fft_1d_inplace, 2},
    {NULL, NULL, 0}
};

void R_init_oxidizemath(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
