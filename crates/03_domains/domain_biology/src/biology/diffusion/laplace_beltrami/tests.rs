// [cite:graph_parameters_rust]
use super::*;
use crate::biology::morphogenesis::reaction::{GrayScottKinetics, SchnakenbergKinetics};
use crate::biology::morphogenesis::{DiffusionCoeff, TuringSystem};
use math_commons::ast::{CompiledExpr, parse};
use math_commons::math_kernel::types::Dimension;
use pure_math::pure_math::differential_geometry::buckled_flow::BuckledSurfaceFlow;
use pure_math::pure_math::differential_geometry::surface::{
    CompiledHeightfieldSurface, KleinBottle, Sphere, Torus,
};
use std::f64::consts::{PI, TAU};
use verified_engine::allocator::is_allocation_locked;
use verified_engine::engine::VerifiedEngine;

#[test]
fn turing_and_buckled_flow_steps_allocate_zero_bytes_under_verified_engine() {
    let torus = Torus {
        major_radius: 2.2,
        minor_radius: 0.7,
    };
    let (nu, nv) = (18, 18);
    let diff = LaplaceBeltramiDiffusion2D::from_surface(
        &torus,
        SurfaceTopology::PeriodicTorus,
        (0.0, TAU),
        (0.0, TAU),
        nu,
        nv,
    );
    let schnak = SchnakenbergKinetics::new(0.1, 0.9);
    let len = nu * nv;
    let mut turing = TuringSystem::new_with_kinetics(
        Dimension(len),
        DiffusionCoeff(0.05),
        DiffusionCoeff(1.0),
        schnak,
        diff.clone(),
    );
    for k in 0..len {
        turing.u_mut()[k] = 1.0 + 0.05 * (k as f64 * 0.37).sin();
        turing.v_mut()[k] = 0.9;
    }
    let mut flow = BuckledSurfaceFlow::from_parametric(
        &torus,
        SurfaceTopology::PeriodicTorus,
        (0.0, TAU),
        (0.0, TAU),
        nu,
        nv,
    );

    let (ok, metrics) = VerifiedEngine::run_verified(|| {
        assert!(is_allocation_locked());
        turing.step(0.005);
        flow.step_buckled(turing.u(), 1.0, 0.2, 0.05, 0.1, 0.005)
    });
    assert!(ok);
    assert!(metrics.function_calls >= 2);
    assert!(!is_allocation_locked());

    let gs = GrayScottKinetics::new(0.037, 0.06);
    let mut gs_sys = TuringSystem::new_with_kinetics(
        Dimension(len),
        DiffusionCoeff(0.02),
        DiffusionCoeff(0.01),
        gs,
        diff,
    );
    gs_sys.u_mut().fill(1.0);
    gs_sys.v_mut().fill(0.25);
    let ((), gs_metrics) = VerifiedEngine::run_verified(|| {
        assert!(is_allocation_locked());
        gs_sys.step(0.01);
    });
    assert!(gs_metrics.function_calls >= 1);
    assert!(!is_allocation_locked());
}

#[test]
fn torus_and_klein_bottle_propagate_seamlessly_across_wrapped_and_twisted_seams() {
    let torus = Torus {
        major_radius: 2.0,
        minor_radius: 0.6,
    };
    let (nu, nv) = (20, 20);
    let periodic = LaplaceBeltramiDiffusion2D::from_surface(
        &torus,
        SurfaceTopology::PeriodicTorus,
        (0.0, TAU),
        (0.0, TAU),
        nu,
        nv,
    );
    let clamped = LaplaceBeltramiDiffusion2D::from_surface(
        &torus,
        SurfaceTopology::OpenNeumann,
        (0.0, TAU),
        (0.0, TAU),
        nu,
        nv,
    );
    let mut state_periodic = vec![0.0_f64; nu * nv];
    state_periodic[flatten_2d_index(0, 0, nv)] = 1.0;
    let mut state_clamped = state_periodic.clone();
    let mut next = vec![0.0_f64; nu * nv];

    for _ in 0..6 {
        periodic.map_diffusion([&state_periodic], [0.2], |idx, curr, diffs| {
            next[idx] = curr[0] + 0.005 * diffs[0];
        });
        state_periodic.copy_from_slice(&next);

        clamped.map_diffusion([&state_clamped], [0.2], |idx, curr, diffs| {
            next[idx] = curr[0] + 0.005 * diffs[0];
        });
        state_clamped.copy_from_slice(&next);
    }

    assert!(state_periodic[flatten_2d_index(0, nu - 1, nv)] > 1e-3);
    assert!(state_periodic[flatten_2d_index(nv - 1, 0, nv)] > 1e-3);
    assert_eq!(state_clamped[flatten_2d_index(0, nu - 1, nv)], 0.0);

    // KleinBottle twisted seam maps (i = nu - 1, j = 3) across u = 2pi -> (i = 0, j = (nv - 3) % nv = 17)
    let klein = KleinBottle { radius: 2.5 };
    let klein_op = LaplaceBeltramiDiffusion2D::from_surface(
        &klein,
        SurfaceTopology::TwistedKlein,
        (0.0, TAU),
        (0.0, TAU),
        nu,
        nv,
    );
    let mut k_state = vec![0.0_f64; nu * nv];
    k_state[flatten_2d_index(3, nu - 1, nv)] = 1.0;
    klein_op.map_diffusion([&k_state], [0.25], |idx, curr, diffs| {
        next[idx] = curr[0] + 0.01 * diffs[0];
    });
    let partner_j = (nv - 3) % nv;
    assert_eq!(partner_j, 17);
    let twisted_target = next[flatten_2d_index(partner_j, 0, nv)];
    let untwisted_target = next[flatten_2d_index(3, 0, nv)];
    assert!(
        twisted_target > 1e-3 && twisted_target > 50.0 * untwisted_target.abs(),
        "Klein seam must route flux to reversing partner j={partner_j} ({twisted_target}) rather than j=3 ({untwisted_target})"
    );
}

#[test]
fn sphere_polar_caps_diffuse_isotropically_without_singularity() {
    let sphere = Sphere { radius: 1.2 };
    let (nu, nv) = (16, 13);
    let sph_op = LaplaceBeltramiDiffusion2D::from_surface(
        &sphere,
        SurfaceTopology::PolarSphere,
        (0.0, TAU),
        (0.0, PI),
        nu,
        nv,
    );
    let mut u_state = vec![0.0_f64; nu * nv];
    for i in 0..nu {
        u_state[flatten_2d_index(0, i, nv)] = 1.0;
    }
    let mut next = vec![0.0_f64; nu * nv];
    for _ in 0..8 {
        let dt = sph_op.clamp_dt(0.005, 0.15);
        sph_op.map_diffusion([&u_state], [0.15], |idx, curr, diffs| {
            next[idx] = curr[0] + dt * diffs[0];
        });
        u_state.copy_from_slice(&next);
    }
    assert!(u_state.iter().all(|v| v.is_finite()));
    let ring1_first = u_state[flatten_2d_index(1, 0, nv)];
    assert!(ring1_first > 0.0);
    for i in 1..nu {
        assert!((u_state[flatten_2d_index(1, i, nv)] - ring1_first).abs() < 1e-10);
    }
}

#[test]
fn torus_curvature_modulates_schnakenberg_patterns() {
    let torus = Torus {
        major_radius: 2.0,
        minor_radius: 0.9,
    };
    let (nu, nv) = (24, 24);
    let torus_op = LaplaceBeltramiDiffusion2D::from_surface(
        &torus,
        SurfaceTopology::PeriodicTorus,
        (0.0, TAU),
        (0.0, TAU),
        nu,
        nv,
    );
    let outer_idx = flatten_2d_index(0, 0, nv);
    let inner_idx = flatten_2d_index(nv / 2, 0, nv);
    assert!(torus_op.gaussian_curvature()[outer_idx] > 0.0);
    assert!(torus_op.gaussian_curvature()[inner_idx] < 0.0);
    assert!(torus_op.metric_anisotropy()[outer_idx] > 1.5);

    let schnak = SchnakenbergKinetics::new(0.1, 0.9);
    let mut sys = TuringSystem::new_with_kinetics(
        Dimension(nu * nv),
        DiffusionCoeff(0.08),
        DiffusionCoeff(1.2),
        schnak,
        torus_op,
    );
    sys.u_mut().fill(1.0);
    sys.v_mut().fill(0.9);
    for i in 0..nu {
        let wave = 0.25 * (4.0 * TAU * i as f64 / nu as f64).cos();
        sys.u_mut()[flatten_2d_index(0, i, nv)] += wave;
        sys.u_mut()[flatten_2d_index(nv / 2, i, nv)] += wave;
    }
    for _ in 0..80 {
        sys.step(0.015);
    }
    let u_after = sys.u();
    let outer_amp = (0..nu)
        .map(|i| (u_after[flatten_2d_index(0, i, nv)] - 1.0).abs())
        .fold(0.0_f64, f64::max);
    let inner_amp = (0..nu)
        .map(|i| (u_after[flatten_2d_index(nv / 2, i, nv)] - 1.0).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        outer_amp > inner_amp * 1.15,
        "Outer positive-K equator ({outer_amp}) must retain higher azimuthal harmonic amplitude than compressed negative-K throat ({inner_amp})"
    );
}

#[test]
fn saddle_anisotropy_modulates_gray_scott_patterns() {
    let expr =
        CompiledExpr::compile_with_vars(&parse("0.7 * (x^2 - y^2)").unwrap(), &["x", "y"]).unwrap();
    let saddle = CompiledHeightfieldSurface::new(expr, &[]);
    let (su, sv) = (21, 21);
    let saddle_op = LaplaceBeltramiDiffusion2D::from_surface(
        &saddle,
        SurfaceTopology::OpenNeumann,
        (-1.5, 1.5),
        (-1.5, 1.5),
        su,
        sv,
    );
    let center = flatten_2d_index(sv / 2, su / 2, sv);
    assert!(saddle_op.gaussian_curvature()[center] < -0.5);
    let off_axis = flatten_2d_index(sv / 2, su - 3, sv);
    assert!(saddle_op.metric_anisotropy()[off_axis] > 1.4);

    let gs = GrayScottKinetics::new(0.037, 0.06);
    let mut gs_saddle = TuringSystem::new_with_kinetics(
        Dimension(su * sv),
        DiffusionCoeff(0.04),
        DiffusionCoeff(0.02),
        gs,
        saddle_op,
    );
    gs_saddle.u_mut().fill(1.0);
    gs_saddle.v_mut().fill(0.0);
    gs_saddle.u_mut()[off_axis] = 0.5;
    gs_saddle.v_mut()[off_axis] = 0.25;
    for _ in 0..15 {
        gs_saddle.step(0.005);
    }
    let gv_after = gs_saddle.v();
    let spread_x = gv_after[flatten_2d_index(sv / 2, su - 2, sv)];
    let spread_y = gv_after[flatten_2d_index(sv / 2 + 1, su - 3, sv)];
    assert!(
        spread_y > spread_x * 1.2,
        "Stretched x-slope (E > G) on saddle must slow x-diffusion ({spread_x}) relative to flat y-direction ({spread_y})"
    );
}

#[test]
fn open_neumann_cos_u_converges_second_order_and_conserves_trapezoidal_mass() {
    let flat_expr = CompiledExpr::compile_with_vars(&parse("0").unwrap(), &["x", "y"]).unwrap();
    let flat = CompiledHeightfieldSurface::new(flat_expr, &[]);
    let mut bnd_errs = Vec::new();
    for n in [17_usize, 33, 65] {
        let op = LaplaceBeltramiDiffusion2D::from_surface(
            &flat,
            SurfaceTopology::OpenNeumann,
            (0.0, PI),
            (0.0, PI),
            n,
            n,
        );
        let mut f = vec![0.0_f64; n * n];
        for i in 0..n {
            let u = PI * (i as f64) / ((n - 1) as f64);
            for j in 0..n {
                f[flatten_2d_index(j, i, n)] = u.cos();
            }
        }
        let mut lap = vec![0.0_f64; n * n];
        op.map_diffusion([&f], [1.0], |idx, _, diffs| lap[idx] = diffs[0]);
        let err_left = (lap[flatten_2d_index(n / 2, 0, n)] + 1.0).abs();
        let err_right = (lap[flatten_2d_index(n / 2, n - 1, n)] - 1.0).abs();
        bnd_errs.push(err_left.max(err_right));
    }
    assert!(bnd_errs[0] / bnd_errs[1] > 3.8 && bnd_errs[1] / bnd_errs[2] > 3.8);

    // Non-orthogonal curved patch with nonzero mixed contravariant term g^{12}
    let skew_expr =
        CompiledExpr::compile_with_vars(&parse("0.5 * x * y").unwrap(), &["x", "y"]).unwrap();
    let skew = CompiledHeightfieldSurface::new(skew_expr, &[]);
    let (nu, nv) = (17, 15);
    let op = LaplaceBeltramiDiffusion2D::from_surface(
        &skew,
        SurfaceTopology::OpenNeumann,
        (-1.0, 1.0),
        (-1.0, 1.0),
        nu,
        nv,
    );
    let mut f = vec![0.0_f64; nu * nv];
    for i in 0..nu {
        for j in 0..nv {
            f[flatten_2d_index(j, i, nv)] = 1.0 + 0.3 * (i as f64).sin() + 0.2 * (j as f64).cos();
        }
    }
    let mut lap = vec![0.0_f64; nu * nv];
    op.map_diffusion([&f], [1.0], |idx, _, diffs| lap[idx] = diffs[0]);
    let div_integral = op.surface_integral(&lap).abs();
    assert!(
        div_integral < 1e-12,
        "Trapezoidal surface integral of OpenNeumann divergence must vanish, got {div_integral}"
    );
}

struct ZeroKinetics2;
impl crate::biology::morphogenesis::ReactionKinetics<2> for ZeroKinetics2 {
    fn reaction(&self, _: [f64; 2]) -> [f64; 2] {
        [0.0, 0.0]
    }
}

#[test]
fn polar_sphere_apply_synchronizes_azimuths() {
    let sphere = Sphere { radius: 1.0 };
    let (nu, nv) = (24, 25);
    let op = LaplaceBeltramiDiffusion2D::from_surface(
        &sphere,
        SurfaceTopology::PolarSphere,
        (0.0, TAU),
        (0.0, PI),
        nu,
        nv,
    );
    let mut cs = ChemicalState::new(1, nu * nv);
    let mut out = ChemicalState::new(1, nu * nv);
    for i in 0..nu {
        cs.species_mut(0)[flatten_2d_index(0, i, nv)] = i as f64;
        cs.species_mut(0)[flatten_2d_index(nv - 1, i, nv)] = (nu - i) as f64;
    }
    DiffusionModel::apply(&op, &cs, &mut out, &[1.0]);
    let n0 = out.species(0)[flatten_2d_index(0, 0, nv)];
    let s0 = out.species(0)[flatten_2d_index(nv - 1, 0, nv)];
    for i in 1..nu {
        assert!((out.species(0)[flatten_2d_index(0, i, nv)] - n0).abs() < 1e-12);
        assert!((out.species(0)[flatten_2d_index(nv - 1, i, nv)] - s0).abs() < 1e-12);
    }
}

#[test]
fn polar_sphere_turing_time_matches_harmonic_decay_and_zero_alloc_substeps() {
    let sphere = Sphere { radius: 1.0 };
    let (nu, nv) = (24, 25);
    let op = LaplaceBeltramiDiffusion2D::from_surface(
        &sphere,
        SurfaceTopology::PolarSphere,
        (0.0, TAU),
        (0.0, PI),
        nu,
        nv,
    );
    let d_u = 0.25;
    let mut sys = TuringSystem::new_with_kinetics(
        Dimension(nu * nv),
        DiffusionCoeff(d_u),
        DiffusionCoeff(d_u),
        ZeroKinetics2,
        op.clone(),
    );
    for i in 0..nu {
        for j in 0..nv {
            let theta = PI * (j as f64) / ((nv - 1) as f64);
            let idx = flatten_2d_index(j, i, nv);
            sys.u_mut()[idx] = theta.cos();
            sys.v_mut()[idx] = 0.0;
        }
    }
    let target_t = 0.20;
    let ((), _) = VerifiedEngine::run_verified(|| {
        for _ in 0..10 {
            sys.step(0.02);
        }
    });
    assert!((sys.time() - target_t).abs() < 1e-12);
    let expected_pole = (-2.0 * d_u * target_t).exp();
    let actual_pole = sys.u()[flatten_2d_index(0, 0, nv)];
    assert!(
        (actual_pole - expected_pole).abs() < 1e-2,
        "Y_1^0 decay mismatch: actual={actual_pole} expected={expected_pole}"
    );

    let (u_in, v_in) = (vec![1.0_f64; nu * nv], vec![0.5_f64; nu * nv]);
    let (mut u_out, mut v_out) = (vec![0.0_f64; nu * nv], vec![0.0_f64; nu * nv]);
    let ((), m) = VerifiedEngine::run_verified(|| {
        SpatialDiffusion::<2>::step_fused(
            &op,
            [&u_in, &v_in],
            [&mut u_out, &mut v_out],
            0.05,
            [d_u, d_u],
            &ZeroKinetics2,
        );
    });
    assert!(m.function_calls > 0);
    assert!((u_out[0] - 1.0).abs() < 1e-12);
}
