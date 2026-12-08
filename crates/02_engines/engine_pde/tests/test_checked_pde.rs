//! Verifies `#![no_std]`-compatible checked constructors across `engine_pde` under `VerifiedAllocator`.

use engine_pde::{FusedStencilStepper, PdeError, SemiImplicitFourierStepper, StencilOperators};
use math_commons::error::MathError;
use math_commons::math_kernel::types::StepSize;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn pde_stencil_checked_constructors_reject_invalid_spacings_without_allocating() {
    let (ok, _) = VerifiedEngine::run_verified(|| {
        assert_eq!(
            StencilOperators::try_new(StepSize(0.0)),
            Err(MathError::StrictlyOutOfBounds {
                value: 0.0,
                min: 0.0,
                max: f64::INFINITY,
            })
        );
        assert_eq!(
            StencilOperators::try_new_2d(StepSize(0.1), StepSize(-0.5)),
            Err(MathError::StrictlyOutOfBounds {
                value: -0.5,
                min: 0.0,
                max: f64::INFINITY,
            })
        );
        assert!(matches!(
            StencilOperators::try_new_3d(StepSize(0.1), StepSize(0.1), StepSize(f64::NAN)),
            Err(MathError::StrictlyOutOfBounds { .. })
        ));
        assert_eq!(
            FusedStencilStepper::try_new(StepSize(-1.0)),
            Err(MathError::StrictlyOutOfBounds {
                value: -1.0,
                min: 0.0,
                max: f64::INFINITY,
            })
        );
        assert!(matches!(
            FusedStencilStepper::try_new_3d(StepSize(0.2), StepSize(0.0), StepSize(0.2)),
            Err(MathError::StrictlyOutOfBounds { .. })
        ));
        StencilOperators::try_new_3d(StepSize(0.1), StepSize(0.2), StepSize(0.5)).is_ok()
            && FusedStencilStepper::try_new_2d(StepSize(0.25), StepSize(0.25)).is_ok()
    });
    assert!(ok);
}

#[test]
fn pde_fourier_checked_constructors_reject_invalid_spacings_without_allocating() {
    let (ok, _) = VerifiedEngine::run_verified(|| {
        assert_eq!(
            SemiImplicitFourierStepper::try_new_1d(0.0),
            Err(MathError::StrictlyOutOfBounds {
                value: 0.0,
                min: 0.0,
                max: f64::INFINITY,
            })
        );
        assert_eq!(
            SemiImplicitFourierStepper::try_new_2d(0.25, -0.1),
            Err(MathError::StrictlyOutOfBounds {
                value: -0.1,
                min: 0.0,
                max: f64::INFINITY,
            })
        );
        assert!(matches!(
            SemiImplicitFourierStepper::try_new_2d(0.25, f64::INFINITY),
            Err(MathError::StrictlyOutOfBounds { .. })
        ));
        let checked =
            SemiImplicitFourierStepper::try_new_2d(0.25, 0.5).expect("valid Fourier spacings");
        checked == SemiImplicitFourierStepper::new_2d(0.25, 0.5)
            && SemiImplicitFourierStepper::try_new_1d(0.25).expect("valid 1D spacing")
                == SemiImplicitFourierStepper::new_1d(0.25)
    });
    assert!(ok);
}

#[test]
fn fused_stepper_try_step_coupled_neumann_zero_alloc_on_valid_buffers() {
    let stepper = FusedStencilStepper::new_3d(StepSize(0.5), StepSize(0.5), StepSize(0.5));
    let src = [1.0_f64; 27];
    let mut dst = [0.0_f64; 27];

    let (ok, _) = VerifiedEngine::run_verified(|| {
        let r1 = stepper.try_step_1d_coupled_neumann(
            27,
            [&src],
            [&mut dst],
            0.01,
            1.0,
            |_, p, c, n, ops| [ops.central_diff_2nd(p[0], c[0], n[0])],
        );
        let r2 = stepper.try_step_2d_coupled_neumann(
            (3, 9),
            [&src],
            [&mut dst],
            0.01,
            1.0,
            |_, c, l, r, u, d, ops| [ops.central_diff_2nd_2d(c[0], l[0], r[0], u[0], d[0])],
        );
        let r3 = stepper.try_step_3d_coupled_neumann(
            (3, 3, 3),
            [&src],
            [&mut dst],
            0.01,
            1.0,
            |_, c, nb, ops| {
                [ops.central_diff_2nd_3d(
                    c[0],
                    [nb.xm[0], nb.xp[0], nb.ym[0], nb.yp[0], nb.zm[0], nb.zp[0]],
                )]
            },
        );
        r1.is_ok() && r2.is_ok() && r3.is_ok()
    });
    assert!(ok);
}

#[test]
fn fused_stepper_try_step_coupled_neumann_zero_alloc_on_undersized_buffers() {
    let stepper = FusedStencilStepper::new_3d(StepSize(0.5), StepSize(0.5), StepSize(0.5));
    let (src, short) = ([1.0_f64; 27], [1.0_f64; 4]);
    let (mut dst, mut short_dst) = ([0.0_f64; 27], [0.0_f64; 4]);

    let (ok, _) = VerifiedEngine::run_verified(|| {
        let e1 = stepper.try_step_1d_coupled_neumann(
            27,
            [&short],
            [&mut dst],
            0.01,
            1.0,
            |_, _, c, _, _| c,
        );
        let e2 = stepper.try_step_2d_coupled_neumann(
            (3, 9),
            [&src],
            [&mut short_dst],
            0.01,
            1.0,
            |_, c, _, _, _, _, _| c,
        );
        let e3 = stepper.try_step_3d_coupled_neumann(
            (3, 3, 3),
            [&short],
            [&mut dst],
            0.01,
            1.0,
            |_, c, _, _| c,
        );
        matches!(e1, Err(PdeError::BufferTooSmall { buffer: "src", .. }))
            && matches!(e2, Err(PdeError::BufferTooSmall { buffer: "dst", .. }))
            && matches!(e3, Err(PdeError::BufferTooSmall { buffer: "src", .. }))
    });
    assert!(ok);
}
