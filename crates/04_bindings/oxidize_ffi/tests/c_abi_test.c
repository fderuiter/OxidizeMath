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

    /* 2. LU solve f32 */
    float a32[4] = {2.0f, 1.0f, 5.0f, 3.0f};
    float b32[2] = {3.0f, 8.0f};
    float x32[2] = {0.0f, 0.0f};
    OxidizeSliceF32 a32_view = {a32, 4};
    OxidizeSliceF32 b32_view = {b32, 2};
    OxidizeMutSliceF32 x32_view = {x32, 2};
    st = oxidize_linalg_lu_solve_f32(a32_view, b32_view, x32_view, 2, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(fabsf(x32[0] - 1.0f) < 1e-5f);
    assert(fabsf(x32[1] - 1.0f) < 1e-5f);

    /* 3. Null pointer error */
    OxidizeSliceF64 null_view = {NULL, 4};
    st = oxidize_linalg_lu_solve_f64(null_view, b_view, x_view, 2, &diag);
    assert(st == OXIDIZE_STATUS_NULL_POINTER);
    assert(diag.status == OXIDIZE_STATUS_NULL_POINTER);
    assert(strcmp(diag.code, "FFI-001") == 0);

    /* 4. Length mismatch error */
    OxidizeSliceF64 short_view = {a, 3};
    st = oxidize_linalg_lu_solve_f64(short_view, b_view, x_view, 2, &diag);
    assert(st == OXIDIZE_STATUS_INVALID_DIMENSION);

    /* 5. Singular matrix error + stack diagnostic fields */
    double singular[4] = {1.0, 2.0, 2.0, 4.0};
    OxidizeSliceF64 sing_view = {singular, 4};
    st = oxidize_linalg_lu_solve_f64(sing_view, b_view, x_view, 2, &diag);
    assert(st == OXIDIZE_STATUS_SINGULAR_MATRIX);
    assert(diag.field_count >= 1);
    assert(strlen(diag.message) > 0);

    /* 6. Cholesky SPD solve + non-SPD error path */
    double spd[4] = {4.0, 1.0, 1.0, 3.0};
    double b_spd[2] = {1.0, 2.0};
    OxidizeSliceF64 spd_view = {spd, 4};
    OxidizeSliceF64 b_spd_view = {b_spd, 2};
    st = oxidize_linalg_cholesky_solve_f64(spd_view, b_spd_view, x_view, 2, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(fabs(4.0 * x[0] + x[1] - 1.0) < 1e-12);

    double indefinite[4] = {-1.0, 0.0, 0.0, 1.0};
    OxidizeSliceF64 indef_view = {indefinite, 4};
    st = oxidize_linalg_cholesky_solve_f64(indef_view, b_spd_view, x_view, 2, &diag);
    assert(st == OXIDIZE_STATUS_NOT_POSITIVE_DEFINITE);

    /* 7. QR least squares f64 */
    double a_tall[6] = {1.0, 0.0, 1.0, 1.0, 1.0, 2.0};
    double b_tall[3] = {1.0, 3.0, 5.0};
    double x_qr[2] = {0.0, 0.0};
    size_t rank = 0;
    OxidizeSliceF64 a_tall_view = {a_tall, 6};
    OxidizeSliceF64 b_tall_view = {b_tall, 3};
    OxidizeMutSliceF64 x_qr_view = {x_qr, 2};
    st = oxidize_linalg_qr_least_squares_f64(a_tall_view, 3, 2, b_tall_view, x_qr_view, &rank, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(rank == 2);
    assert(fabs(x_qr[0] - 1.0) < 1e-12);
    assert(fabs(x_qr[1] - 2.0) < 1e-12);

    /* 8. Curve fitting + null result_out error path */
    double xs[4] = {0.0, 1.0, 2.0, 3.0};
    double ys[4] = {1.0, 3.0, 5.0, 7.0};
    OxidizeSliceF64 xs_view = {xs, 4};
    OxidizeSliceF64 ys_view = {ys, 4};
    OxidizeFitResult fit_res;
    st = oxidize_opt_fit_model_f64(xs_view, ys_view, OXIDIZE_FIT_MODEL_LINEAR, false, &fit_res, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(fit_res.r_squared > 0.999999);
    assert(fit_res.coeff_len == 2);
    assert(fit_res.degree == 1);
    assert(fit_res.valid_points == 4);
    assert(fabs(fit_res.coeffs[0] - 1.0) < 1e-12);
    assert(fabs(fit_res.coeffs[1] - 2.0) < 1e-12);

    st = oxidize_opt_fit_model_f64(xs_view, ys_view, OXIDIZE_FIT_MODEL_LINEAR, false, NULL, &diag);
    assert(st == OXIDIZE_STATUS_NULL_POINTER);

    /* 9. RK4 linear ODE decay y' = -y + invalid parameter path */
    double ode_a[1] = {-1.0};
    double ode_b[1] = {0.0};
    double ode_y[1] = {1.0};
    OxidizeSliceF64 ode_a_view = {ode_a, 1};
    OxidizeSliceF64 ode_b_view = {ode_b, 1};
    OxidizeMutSliceF64 ode_y_view = {ode_y, 1};
    st = oxidize_diffeq_rk4_linear_f64(ode_a_view, ode_b_view, ode_y_view, 1, 0.01, 100, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(fabs(ode_y[0] - exp(-1.0)) < 1e-8);

    st = oxidize_diffeq_rk4_linear_f64(ode_a_view, ode_b_view, ode_y_view, 1, 0.0, 10, &diag);
    assert(st == OXIDIZE_STATUS_INVALID_PARAMETER);

    /* 10. Crank-Nicolson 1D diffusion + non-zero Dirichlet + invalid enum/grid paths */
    double u[16];
    const double dx = 6.28318530717958647692 / 16.0;
    for (int i = 0; i < 16; ++i) {
        u[i] = sin((double)i * dx);
    }
    OxidizeMutSliceF64 u_view = {u, 16};
    st = oxidize_pde_crank_nicolson_1d_f64(
        u_view, dx, 0.1, 0.05, 1, OXIDIZE_BOUNDARY_CONDITION_PERIODIC, 0.0, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(fabs(u[4] - exp(-0.005)) < 2e-2);

    double u_dir[11];
    for (int i = 0; i < 11; ++i) {
        u_dir[i] = 0.0;
    }
    OxidizeMutSliceF64 u_dir_view = {u_dir, 11};
    st = oxidize_pde_crank_nicolson_1d_f64(
        u_dir_view, 0.1, 0.5, 0.1, 200, OXIDIZE_BOUNDARY_CONDITION_DIRICHLET, 25.0, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(fabs(u_dir[5] - 25.0) < 1e-3);

    st = oxidize_pde_crank_nicolson_1d_f64(
        u_dir_view, 0.1, 0.5, 0.05, 1, OXIDIZE_BOUNDARY_CONDITION_DIRICHLET, nan(""), &diag);
    assert(st == OXIDIZE_STATUS_INVALID_PARAMETER);
    assert(strcmp(diag.code, "FFI-007") == 0);

    st = oxidize_pde_crank_nicolson_1d_f64(u_dir_view, 0.1, 0.5, 0.05, 1, -1, 0.0, &diag);
    assert(st == OXIDIZE_STATUS_INVALID_PARAMETER);
    assert(strcmp(diag.code, "FFI-005") == 0);

    st = oxidize_opt_fit_model_f64(xs_view, ys_view, 99, false, &fit_res, &diag);
    assert(st == OXIDIZE_STATUS_INVALID_PARAMETER);
    assert(strcmp(diag.code, "FFI-004") == 0);

    /* Overlapping input/output buffers must be rejected before creating Rust slices */
    OxidizeMutSliceF64 overlap_b_view = {b, 2};
    st = oxidize_linalg_lu_solve_f64(a_view, b_view, overlap_b_view, 2, &diag);
    assert(st == OXIDIZE_STATUS_INVALID_PARAMETER);
    assert(strcmp(diag.code, "FFI-006") == 0);

    OxidizeMutSliceF64 overlap_a_view = {a + 1, 2};
    st = oxidize_linalg_cholesky_solve_f64(a_view, b_view, overlap_a_view, 2, &diag);
    assert(st == OXIDIZE_STATUS_INVALID_PARAMETER);
    assert(strcmp(diag.code, "FFI-006") == 0);

    double u_tiny[1] = {1.0};
    OxidizeMutSliceF64 u_tiny_view = {u_tiny, 1};
    st = oxidize_pde_crank_nicolson_1d_f64(
        u_tiny_view, 0.1, 0.1, 0.01, 1, OXIDIZE_BOUNDARY_CONDITION_PERIODIC, 0.0, &diag);
    assert(st == OXIDIZE_STATUS_INVALID_DIMENSION);

    /* 11. Radix-2 1D FFT forward + inverse round-trip + invalid length error path */
    double fft_buf[8] = {1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0};
    const double fft_expected[8] = {1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0};
    OxidizeMutSliceF64 fft_view = {fft_buf, 8};
    st = oxidize_pde_fft_1d_inplace_f64(fft_view, false, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    st = oxidize_pde_fft_1d_inplace_f64(fft_view, true, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    for (int i = 0; i < 8; ++i) {
        assert(fabs(fft_buf[i] - fft_expected[i]) < 1e-12);
    }

    double fft_bad[6] = {1.0, 0.0, 2.0, 0.0, 3.0, 0.0};
    OxidizeMutSliceF64 fft_bad_view = {fft_bad, 6};
    st = oxidize_pde_fft_1d_inplace_f64(fft_bad_view, false, &diag);
    assert(st == OXIDIZE_STATUS_INVALID_DIMENSION);

    /* 12. CSR graph solvers: Dijkstra, Dinic max-flow, Tarjan SCC, bipartite matching, Brandes */
    size_t g_rp[4] = {0, 2, 3, 3};
    size_t g_ci[3] = {1, 2, 2};
    double g_w[3] = {1.5, 5.0, 2.0};
    double g_dist[3] = {0.0, 0.0, 0.0};
    size_t g_parent[3] = {0, 0, 0};
    OxidizeSliceUsize g_rp_v = {g_rp, 4};
    OxidizeSliceUsize g_ci_v = {g_ci, 3};
    OxidizeSliceF64 g_w_v = {g_w, 3};
    OxidizeMutSliceF64 g_dist_v = {g_dist, 3};
    OxidizeMutSliceUsize g_parent_v = {g_parent, 3};
    st = oxidize_graph_dijkstra_f64(3, g_rp_v, g_ci_v, g_w_v, 0, g_dist_v, g_parent_v, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(fabs(g_dist[2] - 3.5) < 1e-12);
    assert(g_parent[2] == 1);

    size_t f_rp[5] = {0, 2, 4, 5, 5};
    size_t f_ci[5] = {1, 2, 2, 3, 3};
    double f_cap[5] = {3.0, 2.0, 1.0, 2.0, 3.0};
    double flow = 0.0;
    OxidizeSliceUsize f_rp_v = {f_rp, 5};
    OxidizeSliceUsize f_ci_v = {f_ci, 5};
    OxidizeSliceF64 f_cap_v = {f_cap, 5};
    st = oxidize_graph_dinic_max_flow_f64(4, f_rp_v, f_ci_v, f_cap_v, 0, 3, &flow, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(fabs(flow - 5.0) < 1e-12);

    size_t s_rp[4] = {0, 1, 3, 3};
    size_t s_ci[3] = {1, 0, 2};
    size_t s_comp[3] = {0, 0, 0};
    size_t n_scc = 0;
    OxidizeSliceUsize s_rp_v = {s_rp, 4};
    OxidizeSliceUsize s_ci_v = {s_ci, 3};
    OxidizeMutSliceUsize s_comp_v = {s_comp, 3};
    st = oxidize_graph_tarjan_scc(3, s_rp_v, s_ci_v, s_comp_v, &n_scc, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(n_scc == 2);
    assert(s_comp[0] == s_comp[1] && s_comp[0] != s_comp[2]);

    size_t b_rp[3] = {0, 2, 3};
    size_t b_ci[3] = {0, 1, 0};
    size_t ml[2] = {0, 0};
    size_t mr[2] = {0, 0};
    size_t matched = 0;
    OxidizeSliceUsize b_rp_v = {b_rp, 3};
    OxidizeSliceUsize b_ci_v = {b_ci, 3};
    OxidizeMutSliceUsize ml_v = {ml, 2};
    OxidizeMutSliceUsize mr_v = {mr, 2};
    st = oxidize_graph_bipartite_matching(2, 2, b_rp_v, b_ci_v, ml_v, mr_v, &matched, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(matched == 2);

    size_t p_rp[4] = {0, 1, 3, 4};
    size_t p_ci[4] = {1, 0, 2, 1};
    double bc[3] = {0.0, 0.0, 0.0};
    OxidizeSliceUsize p_rp_v = {p_rp, 4};
    OxidizeSliceUsize p_ci_v = {p_ci, 4};
    OxidizeMutSliceF64 bc_v = {bc, 3};
    st = oxidize_graph_brandes_betweenness_f64(3, p_rp_v, p_ci_v, true, false, bc_v, &diag);
    assert(st == OXIDIZE_STATUS_OK);
    assert(fabs(bc[1] - 1.0) < 1e-12);

    printf("c_abi_test passed (oxidize_ffi %s)\n", ver);
    return 0;
}
