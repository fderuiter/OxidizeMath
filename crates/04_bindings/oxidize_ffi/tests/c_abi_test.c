#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "oxidizemath.h"

int main(void) {
    const char *ver = oxidize_ffi_version();
    assert(ver != NULL && strlen(ver) > 0);

    OxidizeDiagnosticBuffer diag;
    oxidize_diagnostic_clear(&diag);
    assert(diag.status == OXIDIZE_STATUS_OK);

    /* 1. LU solve f64 */
    double a[4] = {2.0, 1.0, 5.0, 3.0};
    double b[2] = {3.0, 8.0};
    double x[2] = {0.0, 0.0};
    OxidizeSliceF64 a_view = {a, 4};
    OxidizeSliceF64 b_view = {b, 2};
    OxidizeMutSliceF64 x_view = {x, 2};
    OxidizeStatus st = oxidize_linalg_lu_solve_f64(a_view, b_view, x_view, 2, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(fabs(x[0] - 1.0) < 1e-12);
    assert(fabs(x[1] - 1.0) < 1e-12);

    /* 2. Null pointer error */
    OxidizeSliceF64 null_view = {NULL, 4};
    st = oxidize_linalg_lu_solve_f64(null_view, b_view, x_view, 2, &diag);
    assert(st == OXIDIZE_STATUS_NULL_POINTER);
    assert(diag.status == OXIDIZE_STATUS_NULL_POINTER);
    assert(strcmp(diag.code, "FFI-001") == 0);

    /* 3. Length mismatch error */
    OxidizeSliceF64 short_view = {a, 3};
    st = oxidize_linalg_lu_solve_f64(short_view, b_view, x_view, 2, &diag);
    assert(st == OXIDIZE_STATUS_INVALID_DIMENSION);

    /* 4. Singular matrix error + stack diagnostic fields */
    double singular[4] = {1.0, 2.0, 2.0, 4.0};
    OxidizeSliceF64 sing_view = {singular, 4};
    st = oxidize_linalg_lu_solve_f64(sing_view, b_view, x_view, 2, &diag);
    assert(st == OXIDIZE_STATUS_SINGULAR_MATRIX);
    assert(diag.field_count >= 1);
    assert(strlen(diag.message) > 0);

    /* 5. Cholesky SPD solve */
    double spd[4] = {4.0, 1.0, 1.0, 3.0};
    double b_spd[2] = {1.0, 2.0};
    OxidizeSliceF64 spd_view = {spd, 4};
    OxidizeSliceF64 b_spd_view = {b_spd, 2};
    st = oxidize_linalg_cholesky_solve_f64(spd_view, b_spd_view, x_view, 2, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(fabs(4.0 * x[0] + x[1] - 1.0) < 1e-12);

    /* 6. Curve fitting */
    double xs[4] = {0.0, 1.0, 2.0, 3.0};
    double ys[4] = {1.0, 3.0, 5.0, 7.0};
    OxidizeSliceF64 xs_view = {xs, 4};
    OxidizeSliceF64 ys_view = {ys, 4};
    OxidizeFitResult fit_res;
    st = oxidize_opt_fit_model_f64(xs_view, ys_view, OXIDIZE_FIT_MODEL_LINEAR, false, &fit_res, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(fit_res.r_squared > 0.999999);

    /* 7. RK4 linear ODE decay y' = -y */
    double ode_a[1] = {-1.0};
    double ode_b[1] = {0.0};
    double ode_y[1] = {1.0};
    OxidizeSliceF64 ode_a_view = {ode_a, 1};
    OxidizeSliceF64 ode_b_view = {ode_b, 1};
    OxidizeMutSliceF64 ode_y_view = {ode_y, 1};
    st = oxidize_diffeq_rk4_linear_f64(ode_a_view, ode_b_view, ode_y_view, 1, 0.01, 100, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(fabs(ode_y[0] - exp(-1.0)) < 1e-8);

    /* 8. Crank-Nicolson 1D diffusion */
    double u[16];
    const double dx = 6.28318530717958647692 / 16.0;
    for (int i = 0; i < 16; ++i) {
        u[i] = sin((double)i * dx);
    }
    OxidizeMutSliceF64 u_view = {u, 16};
    st = oxidize_pde_crank_nicolson_1d_f64(u_view, dx, 0.1, 0.05, 1, OXIDIZE_BOUNDARY_CONDITION_PERIODIC, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(fabs(u[4] - exp(-0.005)) < 2e-2);

    printf("c_abi_test passed (oxidize_ffi %s)\n", ver);
    return 0;
}
