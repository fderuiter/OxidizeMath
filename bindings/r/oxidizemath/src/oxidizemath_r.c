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

SEXP r_oxidize_fit_curve(SEXP xs_sexp, SEXP ys_sexp, SEXP model_sexp, SEXP log_mode_sexp) {
    SEXP xs_real = PROTECT(Rf_coerceVector(xs_sexp, REALSXP));
    SEXP ys_real = PROTECT(Rf_coerceVector(ys_sexp, REALSXP));
    int model = Rf_asInteger(model_sexp);
    bool log_mode = Rf_asLogical(log_mode_sexp) != 0;
    OxidizeFitResult fit_res;
    OxidizeDiagnosticBuffer diag;
    oxidize_diagnostic_clear(&diag);
    OxidizeSliceF64 xs_view = {REAL(xs_real), (size_t)XLENGTH(xs_real)};
    OxidizeSliceF64 ys_view = {REAL(ys_real), (size_t)XLENGTH(ys_real)};
    OxidizeStatus st = oxidize_opt_fit_model_f64(
        xs_view, ys_view, (OxidizeFitModel)model, log_mode, &fit_res, &diag);
    if (st != OXIDIZE_STATUS_OK) {
        UNPROTECT(2);
        check_oxidize_status(st, &diag);
    }
    SEXP out = PROTECT(Rf_allocVector(VECSXP, 3));
    SEXP names = PROTECT(Rf_allocVector(STRSXP, 3));
    SEXP coeffs = PROTECT(Rf_allocVector(REALSXP, (R_xlen_t)fit_res.coeff_len));
    for (size_t i = 0; i < fit_res.coeff_len; ++i) {
        REAL(coeffs)[i] = fit_res.coeffs[i];
    }
    SET_VECTOR_ELT(out, 0, coeffs);
    SET_VECTOR_ELT(out, 1, Rf_ScalarReal(fit_res.r_squared));
    SET_VECTOR_ELT(out, 2, Rf_ScalarReal(fit_res.rmse));
    SET_STRING_ELT(names, 0, Rf_mkChar("coeffs"));
    SET_STRING_ELT(names, 1, Rf_mkChar("r_squared"));
    SET_STRING_ELT(names, 2, Rf_mkChar("rmse"));
    Rf_setAttrib(out, R_NamesSymbol, names);
    UNPROTECT(5);
    return out;
}

SEXP r_oxidize_rk4_linear(SEXP a_sexp, SEXP b_sexp, SEXP y_sexp, SEXP dt_sexp, SEXP steps_sexp) {
    SEXP a_real = PROTECT(Rf_coerceVector(a_sexp, REALSXP));
    SEXP b_real = PROTECT(Rf_coerceVector(b_sexp, REALSXP));
    SEXP y_copy = PROTECT(Rf_duplicate(Rf_coerceVector(y_sexp, REALSXP)));
    double dt = Rf_asReal(dt_sexp);
    int steps = Rf_asInteger(steps_sexp);
    size_t dim = (size_t)XLENGTH(y_copy);
    OxidizeDiagnosticBuffer diag;
    oxidize_diagnostic_clear(&diag);
    OxidizeSliceF64 a_view = {REAL(a_real), (size_t)XLENGTH(a_real)};
    OxidizeSliceF64 b_view = {REAL(b_real), (size_t)XLENGTH(b_real)};
    OxidizeMutSliceF64 y_view = {REAL(y_copy), dim};
    OxidizeStatus st = oxidize_diffeq_rk4_linear_f64(
        a_view, b_view, y_view, dim, dt, (size_t)(steps > 0 ? steps : 0), &diag);
    UNPROTECT(3);
    check_oxidize_status(st, &diag);
    return y_copy;
}

SEXP r_oxidize_crank_nicolson_1d(SEXP u_sexp, SEXP dx_sexp, SEXP diff_sexp, SEXP dt_sexp, SEXP steps_sexp, SEXP bc_sexp) {
    SEXP u_copy = PROTECT(Rf_duplicate(Rf_coerceVector(u_sexp, REALSXP)));
    double dx = Rf_asReal(dx_sexp);
    double diff = Rf_asReal(diff_sexp);
    double dt = Rf_asReal(dt_sexp);
    int steps = Rf_asInteger(steps_sexp);
    int bc = Rf_asInteger(bc_sexp);
    OxidizeDiagnosticBuffer diag;
    oxidize_diagnostic_clear(&diag);
    OxidizeMutSliceF64 u_view = {REAL(u_copy), (size_t)XLENGTH(u_copy)};
    OxidizeStatus st = oxidize_pde_crank_nicolson_1d_f64(
        u_view, dx, diff, dt, (size_t)(steps > 0 ? steps : 0), (OxidizeBoundaryCondition)bc, &diag);
    UNPROTECT(1);
    check_oxidize_status(st, &diag);
    return u_copy;
}

static const R_CallMethodDef CallEntries[] = {
    {"r_oxidize_ffi_version", (DL_FUNC)&r_oxidize_ffi_version, 0},
    {"r_oxidize_lu_solve", (DL_FUNC)&r_oxidize_lu_solve, 3},
    {"r_oxidize_cholesky_solve", (DL_FUNC)&r_oxidize_cholesky_solve, 3},
    {"r_oxidize_fit_curve", (DL_FUNC)&r_oxidize_fit_curve, 4},
    {"r_oxidize_rk4_linear", (DL_FUNC)&r_oxidize_rk4_linear, 5},
    {"r_oxidize_crank_nicolson_1d", (DL_FUNC)&r_oxidize_crank_nicolson_1d, 6},
    {NULL, NULL, 0}
};

void R_init_oxidizemath(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
}
