// [cite:engine_pde]
use crate::{
    BoundaryCondition, ExplicitSpdeStencilStepper, FusedStencilStepper, OxidizeRng, PdeError,
    ScalarWorkspace, SemiImplicitFourierStepper, SpdeNoiseKind, SplitStepSpdeStencilStepper,
    StencilOperators, try_dealias_1d_spectrum, try_fft_1d_inplace, try_inject_additive_noise_1d,
};
use math_commons::error::MathError;
use math_commons::math_kernel::types::StepSize;
use math_diagnostics::{Diagnostic, Severity};

fn assert_stack_error_traits<
    E: Copy + Clone + PartialEq + Eq + core::fmt::Display + core::error::Error + Diagnostic,
>() {
}

#[test]
fn pde_error_is_copy_and_diagnostic() {
    assert_stack_error_traits::<PdeError>();
    let err = PdeError::NonRadix2Dimension { axis: "n", size: 6 };
    let copy_err = err;
    assert_eq!(err, copy_err);
    assert_eq!(err.code(), "PDE-002");
    assert_eq!(Diagnostic::severity(&err), Severity::Error);
}

#[test]
fn stencil_and_fused_try_new_available_in_no_std() {
    assert!(StencilOperators::try_new(StepSize(0.1)).is_ok());
    assert!(StencilOperators::try_new_2d(StepSize(0.1), StepSize(0.2)).is_ok());
    assert!(StencilOperators::try_new_3d(StepSize(0.1), StepSize(0.2), StepSize(0.3)).is_ok());
    assert!(StencilOperators::try_new(StepSize(0.0)).is_err());

    assert!(FusedStencilStepper::try_new(StepSize(0.1)).is_ok());
    assert!(FusedStencilStepper::try_new_2d(StepSize(0.1), StepSize(0.2)).is_ok());
    assert!(FusedStencilStepper::try_new_3d(StepSize(0.1), StepSize(0.2), StepSize(0.3)).is_ok());
    assert!(FusedStencilStepper::try_new(StepSize(-0.1)).is_err());
}

#[test]
fn stencil_eval_and_biharmonic_try_companions_reject_bad_bounds() {
    let ops = StencilOperators::try_new_2d(StepSize(0.5), StepSize(0.5)).unwrap();
    let u = [0.0_f64; 9];
    assert_eq!(
        ops.try_laplacian_1d_at(&u, 9, 9, BoundaryCondition::Periodic),
        Err(PdeError::IndexOutOfBounds {
            axis: "x",
            index: 9,
            len: 9
        })
    );
    assert_eq!(
        ops.try_eval_biharmonic_2d(&u, 3, 3, 0, 9, BoundaryCondition::Periodic),
        Err(PdeError::IndexOutOfBounds {
            axis: "y",
            index: 9,
            len: 3
        })
    );
    let mut out = [0.0_f64; 4];
    assert!(matches!(
        ops.try_compute_laplacian_2d(&u, 3, 3, BoundaryCondition::Periodic, &mut out),
        Err(PdeError::BufferTooSmall {
            required: 9,
            actual: 4,
            ..
        })
    ));
}

#[test]
fn fft_and_fourier_try_companions_validate_radix2_and_workspace() {
    let mut spec = [0.0_f64; 12];
    assert!(matches!(
        try_fft_1d_inplace(&mut spec, 6, false),
        Err(PdeError::NonRadix2Dimension { size: 6, .. })
    ));
    assert!(matches!(
        try_dealias_1d_spectrum(&mut spec[..2], 4),
        Err(PdeError::BufferTooSmall {
            required: 8,
            actual: 2,
            ..
        })
    ));

    assert_eq!(
        SemiImplicitFourierStepper::try_new_1d(0.0),
        Err(MathError::StrictlyOutOfBounds {
            value: 0.0,
            min: 0.0,
            max: f64::INFINITY,
        })
    );
    let stepper = SemiImplicitFourierStepper::try_new_1d(0.25).unwrap();
    let mut phi = [0.1_f64; 8];
    let mut tiny_buf = [0.0_f64; 4];
    let mut ws = ScalarWorkspace::new(&mut tiny_buf);
    let mut rng = OxidizeRng::new(7);
    assert!(matches!(
        stepper.try_step_cahn_hilliard_1d(&mut phi, 1.0, 0.1, 0.0, 0.01, &mut ws, &mut rng),
        Err(PdeError::Math(MathError::WorkspaceTooSmall { .. }))
    ));
}

#[test]
fn spde_noise_and_stencil_steppers_validate_inputs() {
    let ops = StencilOperators::try_new_2d(StepSize(0.5), StepSize(0.5)).unwrap();
    let stepper =
        ExplicitSpdeStencilStepper::new(ops, BoundaryCondition::Periodic, SpdeNoiseKind::None);
    let mut u = [1.0_f64; 4];
    let mut scratch = [0.0_f64; 2];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    let mut rng = OxidizeRng::new(11);
    assert_eq!(
        stepper.try_step_1d(&mut u, -0.1, |_, v, _, _| -v, &mut ws, &mut rng),
        Err(PdeError::InvalidParameter { parameter: "dt" })
    );

    let split =
        SplitStepSpdeStencilStepper::new(ops, BoundaryCondition::Periodic, SpdeNoiseKind::None, 2);
    assert!(matches!(
        split.try_step_reaction_diffusion_2d(&mut u, 2, 2, 0.1, 0.01, |v| -v, &mut ws, &mut rng),
        Err(PdeError::Math(MathError::WorkspaceTooSmall { .. }))
    ));

    assert_eq!(
        try_inject_additive_noise_1d(
            &mut u,
            0.0,
            0.01,
            0.1,
            BoundaryCondition::Periodic,
            &mut ws,
            &mut rng
        ),
        Err(PdeError::InvalidParameter { parameter: "dx" })
    );
}

#[cfg(feature = "std")]
#[test]
fn pde_error_preserves_root_math_error_code_and_type() {
    let wrapped = PdeError::from(MathError::WorkspaceTooSmall {
        required: 16,
        available: 4,
    });
    let meta = wrapped.metadata();
    assert_eq!(
        meta.get("code").map(std::string::String::as_str),
        Some("MATH-005")
    );
    assert_eq!(
        meta.get("wrapper_code").map(std::string::String::as_str),
        Some("PDE-007")
    );
    assert_eq!(
        meta.get("root_error_type").map(std::string::String::as_str),
        Some("MathError")
    );
    assert_eq!(
        meta.get("error_type").map(std::string::String::as_str),
        Some("PdeError")
    );
}

#[test]
fn dirichlet_sampling_and_biharmonic_borders_use_boundary_value() {
    let ops1 = StencilOperators::try_new(StepSize(0.5)).unwrap();
    let u1 = [99.0, 2.0, 3.0, 99.0];
    let bc = BoundaryCondition::Dirichlet(5.0);
    assert_eq!(bc.sample_1d(&u1, 4, 1), (5.0, 2.0, 3.0));
    assert_eq!(bc.sample_1d(&u1, 4, 2), (2.0, 3.0, 5.0));
    let lap1 = ops1.try_laplacian_1d_at(&u1, 4, 1, bc).unwrap();
    assert!((lap1 - (3.0 - 4.0 + 5.0) * 4.0).abs() < 1e-12);

    let mut u2 = [99.0_f64; 16];
    u2[5] = 2.0;
    u2[6] = 3.0;
    u2[9] = 4.0;
    u2[10] = 6.0;
    assert_eq!(bc.sample_2d(&u2, 4, 4, 1, 1), (2.0, 5.0, 3.0, 5.0, 4.0));

    let mut u3 = [99.0_f64; 64];
    u3[1 + 4 + 16] = 2.0;
    let (c3, nb3) = bc.sample_3d(&u3, 4, 4, 4, 1, 1, 1);
    assert_eq!(c3, 2.0);
    assert_eq!((nb3[0], nb3[2], nb3[4]), (5.0, 5.0, 5.0));

    let ops2 = StencilOperators::try_new_2d(StepSize(0.5), StepSize(0.5)).unwrap();
    let const_u = [3.5_f64; 25];
    let mut lap2 = [0.0_f64; 25];
    ops2.try_compute_laplacian_2d(&const_u, 5, 5, BoundaryCondition::Dirichlet(3.5), &mut lap2)
        .unwrap();
    for (x, y) in [(1, 1), (2, 2)] {
        let bh_lap = ops2
            .try_eval_biharmonic_2d_from_laplacian(
                &lap2,
                5,
                5,
                x,
                y,
                BoundaryCondition::Dirichlet(3.5),
            )
            .unwrap();
        let bh_dir = ops2
            .try_eval_biharmonic_2d(&const_u, 5, 5, x, y, BoundaryCondition::Dirichlet(3.5))
            .unwrap();
        assert!(bh_lap.abs() < 1e-12);
        assert!((bh_lap - bh_dir).abs() < 1e-12);
    }
}

#[test]
fn dirichlet_boundary_gradients_and_inflow_upwind_fluxes() {
    let dx = 0.25;
    let ops = StencilOperators::try_new_3d(StepSize(dx), StepSize(dx), StepSize(dx)).unwrap();
    let bc0 = BoundaryCondition::Dirichlet(0.0);
    // u(x) = x * (1 - x) on [0, 1] with 5 nodes => u'(0) = 1.0, u'(1) = -1.0
    let u_quad = [99.0, 0.25 * 0.75, 0.5 * 0.5, 0.75 * 0.25, 99.0];
    let g_left = ops.try_gradient_1d_at(&u_quad, 5, 0, bc0).unwrap();
    let g_right = ops.try_gradient_1d_at(&u_quad, 5, 4, bc0).unwrap();
    assert!((g_left - 1.0).abs() < 1e-12, "got {g_left}");
    assert!((g_right + 1.0).abs() < 1e-12, "got {g_right}");
    assert_eq!(ops.try_gradient_1d_at(&[3.0], 1, 0, bc0).unwrap(), 0.0);
    assert_eq!(ops.try_gradient_1d_at(&[1.0, 2.0], 2, 0, bc0).unwrap(), 0.0);

    let mut u2 = [0.0_f64; 25];
    for y in 0..5 {
        let yf = (y as f64) * dx;
        for x in 0..5 {
            let xf = (x as f64) * dx;
            u2[y * 5 + x] = xf * (1.0 - xf) * yf * (1.0 - yf);
        }
    }
    let (gx, gy) = ops.try_gradient_2d_at(&u2, 5, 5, 0, 2, bc0).unwrap();
    assert!((gx - 0.25).abs() < 1e-12, "got {gx}");
    assert!(gy.abs() < 1e-12, "got {gy}");

    // Inflow upwind from exterior ghost val = 4.0 into zero field
    let ops_u = StencilOperators::try_new_3d(StepSize(0.5), StepSize(0.5), StepSize(0.5)).unwrap();
    let bc4 = BoundaryCondition::Dirichlet(4.0);
    let zeros1 = [0.0_f64; 4];
    let f_in_l = ops_u.try_upwind_1d_at(&zeros1, 4, 0, 2.0, bc4).unwrap();
    let f_in_r = ops_u.try_upwind_1d_at(&zeros1, 4, 3, -2.0, bc4).unwrap();
    assert!((f_in_l - (-16.0)).abs() < 1e-12);
    assert!((f_in_r - (-16.0)).abs() < 1e-12);
    let zeros2 = [0.0_f64; 16];
    let f2 = ops_u
        .try_upwind_2d_at(&zeros2, 4, 4, 0, 0, (2.0, 3.0), bc4)
        .unwrap();
    assert!((f2 - (-40.0)).abs() < 1e-12);
    let zeros3 = [0.0_f64; 64];
    let f3 = ops_u
        .try_upwind_3d_at(&zeros3, 4, 4, 4, 0, 0, 0, (1.0, 1.0, 1.0), bc4)
        .unwrap();
    assert!((f3 - (-24.0)).abs() < 1e-12);
}

#[test]
fn fourier_parameter_guards_reject_invalid_before_dt_zero() {
    let fourier = SemiImplicitFourierStepper::try_new_2d(0.5, 0.5).unwrap();
    let mut h1 = [0.0_f64; 8];
    let mut h2 = [0.0_f64; 16];
    let mut scratch = [0.0_f64; 256];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    let mut rng = OxidizeRng::new(19);

    for bad_lambda in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            fourier.try_step_kpz_1d(&mut h1, 0.1, bad_lambda, 0.0, 0.0, &mut ws, &mut rng),
            Err(PdeError::InvalidParameter {
                parameter: "lambda"
            })
        );
        assert_eq!(
            fourier.try_step_kpz_2d(&mut h2, 4, 4, 0.1, bad_lambda, 0.0, 0.0, &mut ws, &mut rng),
            Err(PdeError::InvalidParameter {
                parameter: "lambda"
            })
        );
    }
    for bad_noise in [-0.1, f64::NAN, f64::INFINITY] {
        assert_eq!(
            fourier.try_step_kpz_1d(&mut h1, 0.1, 0.0, bad_noise, 0.0, &mut ws, &mut rng),
            Err(PdeError::InvalidParameter {
                parameter: "intensity"
            })
        );
        assert_eq!(
            fourier.try_step_cahn_hilliard_1d(&mut h1, 1.0, 0.1, bad_noise, 0.0, &mut ws, &mut rng),
            Err(PdeError::InvalidParameter {
                parameter: "mobility_temp"
            })
        );
        assert_eq!(
            fourier.try_step_cahn_hilliard_2d(
                &mut h2, 4, 4, 1.0, 0.1, bad_noise, 0.0, &mut ws, &mut rng
            ),
            Err(PdeError::InvalidParameter {
                parameter: "mobility_temp"
            })
        );
    }
}

#[test]
fn stencil_and_noise_parameter_guards_reject_invalid_before_dt_zero() {
    let mut h1 = [0.0_f64; 8];
    let mut h2 = [0.0_f64; 16];
    let mut scratch = [0.0_f64; 256];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    let mut rng = OxidizeRng::new(23);

    for bad_noise in [-0.1, f64::NAN, f64::INFINITY] {
        assert_eq!(
            try_inject_additive_noise_1d(
                &mut h1,
                0.5,
                0.0,
                bad_noise,
                BoundaryCondition::Periodic,
                &mut ws,
                &mut rng
            ),
            Err(PdeError::InvalidParameter {
                parameter: "intensity"
            })
        );
    }
    let ops = StencilOperators::try_new_2d(StepSize(0.5), StepSize(0.5)).unwrap();
    let bad_bc = ExplicitSpdeStencilStepper::new(
        ops,
        BoundaryCondition::Dirichlet(f64::NAN),
        SpdeNoiseKind::None,
    );
    assert_eq!(
        bad_bc.try_step_1d(&mut h1, 0.0, |_, v, _, _| v, &mut ws, &mut rng),
        Err(PdeError::InvalidParameter {
            parameter: "boundary"
        })
    );
    let bad_split = SplitStepSpdeStencilStepper::new(
        ops,
        BoundaryCondition::Periodic,
        SpdeNoiseKind::ConservedFlux {
            mobility_temp: -1.0,
        },
        1,
    );
    assert_eq!(
        bad_split.try_step_reaction_diffusion_2d(&mut h2, 4, 4, 0.1, 0.0, |v| v, &mut ws, &mut rng),
        Err(PdeError::InvalidParameter {
            parameter: "mobility_temp"
        })
    );
}

#[test]
fn fused_stepper_try_companions_available_in_no_std() {
    let stepper = FusedStencilStepper::try_new_3d(StepSize(0.5), StepSize(0.5), StepSize(0.5))
        .expect("positive spacings");
    let src = [1.0_f64; 8];
    let mut dst = [0.0_f64; 8];
    assert_eq!(
        stepper.try_step_1d_coupled_neumann(8, [&src], [&mut dst], 0.01, 1.0, |_, p, c, n, ops| {
            [ops.central_diff_2nd(p[0], c[0], n[0])]
        }),
        Ok(())
    );
    assert_eq!(
        stepper.try_step_2d_coupled_neumann(
            (4, 2),
            [&src],
            [&mut dst],
            0.01,
            1.0,
            |_, c, l, r, u, d, ops| [ops.central_diff_2nd_2d(c[0], l[0], r[0], u[0], d[0])],
        ),
        Ok(())
    );
    assert_eq!(
        stepper.try_step_3d_coupled_neumann(
            (2, 2, 2),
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
        ),
        Ok(())
    );
    let mut small = [0.0_f64; 4];
    assert_eq!(
        stepper.try_step_1d_coupled_neumann(8, [&src], [&mut small], 0.01, 1.0, |_, _, c, _, _| c),
        Err(PdeError::BufferTooSmall {
            buffer: "dst",
            required: 8,
            actual: 4,
        })
    );
}
