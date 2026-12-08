//! Integration tests for `StencilOperators` and `FusedStencilStepper` migrated from `pure_math`.

use engine_pde::{FusedStencilStepper, PdeError, StencilNeighbors3D, StencilOperators};
use math_commons::error::MathError;
use math_commons::math_kernel::types::{StepSize, flatten_2d_index, flatten_3d_index};

#[test]
fn test_stencil_operators_precomputation_and_try_constructors() {
    let ops = StencilOperators::new_2d(StepSize(0.5), StepSize(0.25));
    assert!((ops.inv_dx - 2.0).abs() < 1e-12);
    assert!((ops.inv_dy - 4.0).abs() < 1e-12);
    assert!((ops.inv_two_dx - 1.0).abs() < 1e-12);
    assert!((ops.inv_dx_sq - 4.0).abs() < 1e-12);
    assert!((ops.inv_dy_sq - 16.0).abs() < 1e-12);
    assert!((ops.inv_dz_sq - 1.0).abs() < 1e-12);

    let ops_3d =
        StencilOperators::try_new_3d(StepSize(0.5), StepSize(0.25), StepSize(0.2)).unwrap();
    assert!((ops_3d.inv_dy - 4.0).abs() < 1e-12);
    assert!((ops_3d.inv_dz_sq - 25.0).abs() < 1e-12);
    assert!(FusedStencilStepper::try_new_3d(StepSize(1.0), StepSize(1.0), StepSize(0.0)).is_err());
    assert!(matches!(
        StencilOperators::try_new(StepSize(0.0)),
        Err(MathError::StrictlyOutOfBounds { .. })
    ));
    assert!(matches!(
        FusedStencilStepper::try_new_2d(StepSize(0.1), StepSize(-0.1)),
        Err(MathError::StrictlyOutOfBounds { .. })
    ));

    let ops_1d = StencilOperators::new(StepSize(2.0));
    assert!((ops_1d.inv_dx - 0.5).abs() < 1e-12);
    assert!((ops_1d.inv_dy - 1.0).abs() < 1e-12);
    assert!((ops_1d.inv_two_dx - 0.25).abs() < 1e-12);
    assert!((ops_1d.inv_dx_sq - 0.25).abs() < 1e-12);
    assert!((ops_1d.inv_dy_sq - 1.0).abs() < 1e-12);
}

#[test]
#[should_panic(expected = "Step size dx must be positive and non-zero")]
fn test_stencil_operators_invalid_dx() {
    StencilOperators::new(StepSize(0.0));
}

#[test]
#[should_panic(expected = "Step size dy must be positive and non-zero")]
fn test_stencil_operators_invalid_dy() {
    StencilOperators::new_2d(StepSize(1.0), StepSize(-0.5));
}

#[test]
fn test_stencil_operator_evaluations() {
    let dx = 0.2;
    let dy = 0.4;
    let ops = StencilOperators::new_2d(StepSize(dx), StepSize(dy));

    let cd1 = ops.central_diff_1st(1.0, 3.0);
    let cd1_expected = (3.0 - 1.0) / (2.0 * dx);
    assert!((cd1 - cd1_expected).abs() < 1e-12);

    let cd2 = ops.central_diff_2nd(1.0, 4.0, 9.0);
    let cd2_expected = (9.0 - 2.0 * 4.0 + 1.0) / (dx * dx);
    assert!((cd2 - cd2_expected).abs() < 1e-12);

    let cd2_2d = ops.central_diff_2nd_2d(5.0, 2.0, 8.0, 3.0, 7.0);
    let d2x_expected = (8.0 - 2.0 * 5.0 + 2.0) / (dx * dx);
    let d2y_expected = (7.0 - 2.0 * 5.0 + 3.0) / (dy * dy);
    assert!((cd2_2d - (d2x_expected + d2y_expected)).abs() < 1e-12);

    let flux_pos = ops.upwind_flux(2.0, 1.0, 3.0, 5.0);
    let flux_pos_expected = (3.0 * 2.0 - 1.0 * 2.0) / dx;
    assert!((flux_pos - flux_pos_expected).abs() < 1e-12);

    let flux_neg = ops.upwind_flux(-2.0, 1.0, 3.0, 5.0);
    let flux_neg_expected = (5.0 * (-2.0) - 3.0 * (-2.0)) / dx;
    assert!((flux_neg - flux_neg_expected).abs() < 1e-12);
}

#[test]
fn test_3d_coupled_neumann_mass_conservation() {
    let stepper = FusedStencilStepper::new_3d(StepSize(0.5), StepSize(0.5), StepSize(0.5));
    let mut src = [0.0; 6 * 6 * 6];
    let mut dst = [0.0; 6 * 6 * 6];
    src[flatten_3d_index(2, 3, 2, 6, 6)] = 8.0;
    let initial_mass: f64 = src.iter().sum();

    stepper.step_3d_coupled_neumann(
        (6, 6, 6),
        [&src],
        [&mut dst],
        0.02,
        1.0,
        |_idx, curr, nb, ops| {
            [ops.central_diff_2nd_3d(
                curr[0],
                [nb.xm[0], nb.xp[0], nb.ym[0], nb.yp[0], nb.zm[0], nb.zp[0]],
            )]
        },
    );
    let final_mass: f64 = dst.iter().sum();
    assert!((initial_mass - final_mass).abs() < 1e-11);
}

fn schnakenberg_rhs(u: f64, v: f64, lap_u: f64, lap_v: f64) -> [f64; 2] {
    let u2v = u * u * v;
    [0.1 * lap_u + 0.1 - u + u2v, 0.05 * lap_v + 0.9 - u2v]
}

fn sinusoidal_pair(len: usize) -> (Vec<f64>, Vec<f64>) {
    let u = (0..len)
        .map(|i| 1.0 + 0.25 * (0.37 * i as f64).sin())
        .collect();
    let v = (0..len)
        .map(|i| 0.9 + 0.2 * (0.53 * i as f64).cos())
        .collect();
    (u, v)
}

#[test]
fn test_1d_coupled_neumann_exact_parity_across_degenerate_and_interior_grids() {
    let stepper = FusedStencilStepper::new(StepSize(0.5));
    let dt = 0.01;
    for n in [0usize, 1, 2, 3, 17, 64] {
        let (u, v) = sinusoidal_pair(n);
        let (mut nu, mut nv) = (vec![0.0; n], vec![0.0; n]);
        stepper
            .try_step_1d_coupled_neumann(
                n,
                [&u, &v],
                [&mut nu, &mut nv],
                dt,
                1.0,
                |_i, p, c, nx, ops| {
                    let lu = ops.central_diff_2nd(p[0], c[0], nx[0]);
                    let lv = ops.central_diff_2nd(p[1], c[1], nx[1]);
                    schnakenberg_rhs(c[0], c[1], lu, lv)
                },
            )
            .expect("valid 1D buffers");

        for i in 0..n {
            let p = i.saturating_sub(1);
            let nx = (i + 1).min(n - 1);
            let lu = stepper.ops.central_diff_2nd(u[p], u[i], u[nx]);
            let lv = stepper.ops.central_diff_2nd(v[p], v[i], v[nx]);
            let rhs = schnakenberg_rhs(u[i], v[i], lu, lv);
            assert_eq!((nu[i] - (u[i] + dt * rhs[0])).abs(), 0.0);
            assert_eq!((nv[i] - (v[i] + dt * rhs[1])).abs(), 0.0);
        }
    }
}

#[test]
fn test_2d_coupled_neumann_exact_parity_across_degenerate_and_interior_grids() {
    let stepper = FusedStencilStepper::new_2d(StepSize(0.5), StepSize(0.25));
    let dt = 0.005;
    for (w, h) in [
        (0, 4),
        (4, 0),
        (1, 1),
        (1, 4),
        (4, 1),
        (2, 2),
        (2, 5),
        (5, 2),
        (11, 9),
    ] {
        let len = w * h;
        let (u, v) = sinusoidal_pair(len);
        let (mut nu, mut nv) = (vec![0.0; len], vec![0.0; len]);
        stepper
            .try_step_2d_coupled_neumann(
                (w, h),
                [&u, &v],
                [&mut nu, &mut nv],
                dt,
                1.0,
                |_i, c, l, r, up, dn, ops| {
                    let lu = ops.central_diff_2nd_2d(c[0], l[0], r[0], up[0], dn[0]);
                    let lv = ops.central_diff_2nd_2d(c[1], l[1], r[1], up[1], dn[1]);
                    schnakenberg_rhs(c[0], c[1], lu, lv)
                },
            )
            .expect("valid 2D buffers");

        for y in 0..h {
            for x in 0..w {
                let idx = flatten_2d_index(x, y, w);
                let l = if x > 0 { idx - 1 } else { idx };
                let r = if x + 1 < w { idx + 1 } else { idx };
                let up = if y > 0 { idx - w } else { idx };
                let dn = if y + 1 < h { idx + w } else { idx };
                let lu = stepper
                    .ops
                    .central_diff_2nd_2d(u[idx], u[l], u[r], u[up], u[dn]);
                let lv = stepper
                    .ops
                    .central_diff_2nd_2d(v[idx], v[l], v[r], v[up], v[dn]);
                let rhs = schnakenberg_rhs(u[idx], v[idx], lu, lv);
                assert_eq!((nu[idx] - (u[idx] + dt * rhs[0])).abs(), 0.0);
                assert_eq!((nv[idx] - (v[idx] + dt * rhs[1])).abs(), 0.0);
            }
        }
    }
}

#[test]
fn test_3d_coupled_neumann_exact_parity_across_degenerate_and_interior_grids() {
    let stepper = FusedStencilStepper::new_3d(StepSize(0.5), StepSize(0.4), StepSize(0.3));
    let dt = 0.002;
    for (w, h, d) in [
        (0, 3, 3),
        (3, 0, 3),
        (3, 3, 0),
        (1, 1, 1),
        (1, 2, 3),
        (2, 2, 2),
        (5, 4, 6),
    ] {
        let len = w * h * d;
        let slice = w * h;
        let (u, v) = sinusoidal_pair(len);
        let (mut nu, mut nv) = (vec![0.0; len], vec![0.0; len]);
        stepper
            .try_step_3d_coupled_neumann(
                (w, h, d),
                [&u, &v],
                [&mut nu, &mut nv],
                dt,
                1.0,
                |_i, c, nb: StencilNeighbors3D<2>, ops| {
                    let lu = ops.central_diff_2nd_3d(
                        c[0],
                        [nb.xm[0], nb.xp[0], nb.ym[0], nb.yp[0], nb.zm[0], nb.zp[0]],
                    );
                    let lv = ops.central_diff_2nd_3d(
                        c[1],
                        [nb.xm[1], nb.xp[1], nb.ym[1], nb.yp[1], nb.zm[1], nb.zp[1]],
                    );
                    schnakenberg_rhs(c[0], c[1], lu, lv)
                },
            )
            .expect("valid 3D buffers");

        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let idx = flatten_3d_index(x, y, z, w, h);
                    let nb_idx = [
                        if x > 0 { idx - 1 } else { idx },
                        if x + 1 < w { idx + 1 } else { idx },
                        if y > 0 { idx - w } else { idx },
                        if y + 1 < h { idx + w } else { idx },
                        if z > 0 { idx - slice } else { idx },
                        if z + 1 < d { idx + slice } else { idx },
                    ];
                    let lu = stepper
                        .ops
                        .central_diff_2nd_3d(u[idx], nb_idx.map(|j| u[j]));
                    let lv = stepper
                        .ops
                        .central_diff_2nd_3d(v[idx], nb_idx.map(|j| v[j]));
                    let rhs = schnakenberg_rhs(u[idx], v[idx], lu, lv);
                    assert_eq!((nu[idx] - (u[idx] + dt * rhs[0])).abs(), 0.0);
                    assert_eq!((nv[idx] - (v[idx] + dt * rhs[1])).abs(), 0.0);
                }
            }
        }
    }
}

#[test]
fn test_try_step_coupled_neumann_rejects_undersized_buffers() {
    let stepper = FusedStencilStepper::new_3d(StepSize(0.5), StepSize(0.5), StepSize(0.5));
    let src = [1.0_f64; 8];
    let short_src = [1.0_f64; 3];
    let mut dst = [0.0_f64; 8];
    let mut short_dst = [0.0_f64; 5];

    assert_eq!(
        stepper.try_step_1d_coupled_neumann(
            8,
            [&short_src],
            [&mut dst],
            0.01,
            1.0,
            |_, _, c, _, _| c,
        ),
        Err(PdeError::BufferTooSmall {
            buffer: "src",
            required: 8,
            actual: 3,
        })
    );
    assert_eq!(
        stepper.try_step_2d_coupled_neumann(
            (4, 2),
            [&src],
            [&mut short_dst],
            0.01,
            1.0,
            |_, c, _, _, _, _, _| c,
        ),
        Err(PdeError::BufferTooSmall {
            buffer: "dst",
            required: 8,
            actual: 5,
        })
    );
    assert_eq!(
        stepper.try_step_3d_coupled_neumann(
            (2, 2, 2),
            [&short_src],
            [&mut dst],
            0.01,
            1.0,
            |_, c, _, _| c,
        ),
        Err(PdeError::BufferTooSmall {
            buffer: "src",
            required: 8,
            actual: 3,
        })
    );
}

#[test]
fn test_try_step_coupled_neumann_rejects_dimension_overflow() {
    let stepper = FusedStencilStepper::new_3d(StepSize(0.5), StepSize(0.5), StepSize(0.5));
    let src = [1.0_f64; 8];
    let mut dst = [0.0_f64; 8];

    assert!(matches!(
        stepper.try_step_2d_coupled_neumann(
            (usize::MAX, 2),
            [&src],
            [&mut dst],
            0.01,
            1.0,
            |_, c, _, _, _, _, _| c,
        ),
        Err(PdeError::InvalidGridDimension { axis: "grid", .. })
    ));
    assert!(matches!(
        stepper.try_step_3d_coupled_neumann(
            (usize::MAX, 2, 2),
            [&src],
            [&mut dst],
            0.01,
            1.0,
            |_, c, _, _| c,
        ),
        Err(PdeError::InvalidGridDimension { axis: "grid", .. })
    ));
}
