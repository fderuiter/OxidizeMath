//! Integration tests for generic `RealField` stencil evaluators in `engine_pde`.

use engine_pde::{GridBoundary, StencilOperators};
use math_commons::math_kernel::types::StepSize;

#[test]
fn test_generic_stencils_1d_and_2d() {
    let dx = StepSize(0.5);
    let ops = StencilOperators::try_new_3d(dx, dx, dx).expect("valid stencil spacing");

    // 1D quadratic u(x) = x^2 at x = 0, 0.5, 1.0, 1.5 -> u''(x) = 2.0, u'(x) = 2x
    let u_f32 = [0.0_f32, 0.25, 1.0, 2.25];
    let lap_f32 = ops
        .try_laplacian_1d_generic(&u_f32, 4, 1, GridBoundary::Neumann)
        .expect("f32 1d laplacian");
    assert!((lap_f32 - 2.0_f32).abs() < 1e-5);

    let grad_f32 = ops
        .try_gradient_1d_generic(&u_f32, 4, 1, GridBoundary::Neumann)
        .expect("f32 1d gradient");
    assert!((grad_f32 - 1.0_f32).abs() < 1e-5);

    let u_f64 = [0.0_f64, 0.25, 1.0, 2.25];
    let lap_f64 = ops
        .try_laplacian_1d_generic(&u_f64, 4, 1, GridBoundary::Neumann)
        .expect("f64 1d laplacian");
    assert!((lap_f64 - 2.0_f64).abs() < 1e-12);

    // 2D Laplacian & gradient on f32: u(x, y) = x^2 + y^2 -> lap = 4, grad(0.5, 0.5) = (1, 1)
    let mut u2d_f32 = [0.0_f32; 9];
    for y in 0..3 {
        for x in 0..3 {
            let xf = (x as f32) * 0.5;
            let yf = (y as f32) * 0.5;
            u2d_f32[y * 3 + x] = xf * xf + yf * yf;
        }
    }
    let lap2d = ops
        .try_laplacian_2d_generic(&u2d_f32, 3, 3, 1, 1, GridBoundary::Neumann)
        .expect("f32 2d laplacian");
    assert!((lap2d - 4.0_f32).abs() < 1e-5);

    let (gx, gy) = ops
        .try_gradient_2d_generic(&u2d_f32, 3, 3, 1, 1, GridBoundary::Neumann)
        .expect("f32 2d gradient");
    assert!((gx - 1.0_f32).abs() < 1e-5 && (gy - 1.0_f32).abs() < 1e-5);

    let upwind = ops
        .try_upwind_1d_generic(&u_f32, 4, 2, 2.0_f32, GridBoundary::Neumann)
        .expect("f32 1d upwind");
    assert!((upwind - 3.0_f32).abs() < 1e-5);

    let upwind2d = ops
        .try_upwind_2d_generic(
            &u2d_f32,
            3,
            3,
            1,
            1,
            (1.0_f32, -1.0_f32),
            GridBoundary::Neumann,
        )
        .expect("f32 2d upwind");
    assert!(upwind2d.is_finite());
}

#[test]
fn test_generic_stencils_3d() {
    let dx = StepSize(0.5);
    let ops = StencilOperators::try_new_3d(dx, dx, dx).expect("valid stencil spacing");

    // 3D Laplacian, gradient, and upwind on f32: u(x, y, z) = x^2 + y^2 + z^2 -> lap = 6
    let mut u3d_f32 = [0.0_f32; 27];
    for z in 0..3 {
        for y in 0..3 {
            for x in 0..3 {
                let xf = (x as f32) * 0.5;
                let yf = (y as f32) * 0.5;
                let zf = (z as f32) * 0.5;
                u3d_f32[(z * 3 + y) * 3 + x] = xf * xf + yf * yf + zf * zf;
            }
        }
    }
    let lap3d = ops
        .try_laplacian_3d_generic(&u3d_f32, 3, 3, 3, 1, 1, 1, GridBoundary::Neumann)
        .expect("f32 3d laplacian");
    assert!((lap3d - 6.0_f32).abs() < 1e-5);

    let (gx3, gy3, gz3) = ops
        .try_gradient_3d_generic(&u3d_f32, 3, 3, 3, 1, 1, 1, GridBoundary::Neumann)
        .expect("f32 3d gradient");
    assert!((gx3 - 1.0_f32).abs() < 1e-5);
    assert!((gy3 - 1.0_f32).abs() < 1e-5);
    assert!((gz3 - 1.0_f32).abs() < 1e-5);

    let upwind3d = ops
        .try_upwind_3d_generic(
            &u3d_f32,
            3,
            3,
            3,
            1,
            1,
            1,
            (1.0_f32, -1.0_f32, 0.5_f32),
            GridBoundary::Dirichlet(0.0_f32),
        )
        .expect("f32 3d upwind");
    assert!(upwind3d.is_finite());
}
