// [cite:engine_pde]
//! Regression tests for Dirichlet pinning, SymmetricNeumann mass conservation,
//! Strang RK2 temporal order, high-mode spinodal growth, Nyquist Boltzmann spectra,
//! and zero heap allocations under `VerifiedAllocator`.

use engine_pde::{
    BoundaryCondition, ExplicitSpdeStencilStepper, OwnedByteArena, ScalarWorkspace,
    SemiImplicitFourierStepper, SpdeNoiseKind, SplitStepSpdeStencilStepper, StencilOperators,
    fft_1d_inplace, fft_2d_inplace,
};
use math_commons::math_kernel::types::{StepSize, flatten_2d_index};
use math_commons::registry::TOLERANCE_STANDARD;
use math_rng::OxidizeRng;
use verified_engine::allocator::VerifiedAllocator;
use verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: VerifiedAllocator = VerifiedAllocator;

#[test]
fn symmetric_neumann_cahn_hilliard_conserves_mass_and_dirichlet_pins_edges() {
    let (w, h) = (12_usize, 12_usize);
    let ops = StencilOperators::new_2d(StepSize(0.5), StepSize(0.5));
    let mut scratch = vec![0.0_f64; ExplicitSpdeStencilStepper::scratch_len_2d(w, h)];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    let mut rng = OxidizeRng::new(0x57A1_E001_0000_0001);

    let mut phi: Vec<f64> = (0..w * h)
        .map(|i| 0.2 + 0.15 * ((i as f64) * 0.73).sin())
        .collect();
    let initial_mean = phi.iter().sum::<f64>() / ((w * h) as f64);
    let sym_stepper = ExplicitSpdeStencilStepper::new(
        ops,
        BoundaryCondition::SymmetricNeumann,
        SpdeNoiseKind::ConservedFlux { mobility_temp: 0.2 },
    );
    for _ in 0..30 {
        sym_stepper.step_cahn_hilliard_2d(&mut phi, w, h, 0.4, 0.2, 0.0005, &mut ws, &mut rng);
    }
    let final_mean = phi.iter().sum::<f64>() / ((w * h) as f64);
    assert!(
        (final_mean - initial_mean).abs() < TOLERANCE_STANDARD,
        "SymmetricNeumann Cahn-Hilliard drifted mass: {initial_mean} -> {final_mean}"
    );

    // Constant Dirichlet field with corrupted border stays stationary and pins border.
    let val = 0.7;
    let mut phi_dir = vec![val; w * h];
    phi_dir[0] = 99.0;
    phi_dir[w - 1] = -99.0;
    let dir_stepper = ExplicitSpdeStencilStepper::new(
        ops,
        BoundaryCondition::Dirichlet(val),
        SpdeNoiseKind::None,
    );
    dir_stepper.step_cahn_hilliard_2d(&mut phi_dir, w, h, 0.4, 0.2, 0.0005, &mut ws, &mut rng);
    assert_eq!(phi_dir[0], val);
    assert_eq!(phi_dir[w - 1], val);
    for &v in &phi_dir {
        assert!((v - val).abs() < 1e-12, "constant Dirichlet drifted: {v}");
    }

    // 1D explicit stepper pins unpinned Dirichlet edges before reading src.
    let mut u1 = [99.0, 2.0, 2.0, 99.0];
    let dir_1d = ExplicitSpdeStencilStepper::new(
        ops,
        BoundaryCondition::Dirichlet(2.0),
        SpdeNoiseKind::None,
    );
    dir_1d.step_1d(&mut u1, 0.01, |_, _, _, lap| lap, &mut ws, &mut rng);
    assert_eq!(u1, [2.0, 2.0, 2.0, 2.0]);
}

fn run_strang_rd(dt: f64, t_end: f64, w: usize, h: usize) -> Vec<f64> {
    let dx = core::f64::consts::TAU / (w as f64);
    let ops = StencilOperators::new_2d(StepSize(dx), StepSize(dx));
    let stepper =
        SplitStepSpdeStencilStepper::new(ops, BoundaryCondition::Periodic, SpdeNoiseKind::None, 1);
    let mut u = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let xf = (x as f64) * dx;
            let yf = (y as f64) * dx;
            u[flatten_2d_index(x, y, w)] = 0.4 + 0.2 * xf.sin() * yf.cos();
        }
    }
    let mut scratch = vec![0.0_f64; SplitStepSpdeStencilStepper::scratch_len_2d(w, h)];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    let mut rng = OxidizeRng::new(7);
    let steps = (t_end / dt).round() as usize;
    for _ in 0..steps {
        stepper.step_reaction_diffusion_2d(
            &mut u,
            w,
            h,
            0.15,
            dt,
            |v| -0.6 * v + 0.8 * v * v,
            &mut ws,
            &mut rng,
        );
    }
    u
}

#[test]
fn strang_splitting_rk2_achieves_second_order_temporal_convergence() {
    let (w, h, t_end) = (8_usize, 8_usize, 0.08);
    let u_ref = run_strang_rd(0.0005, t_end, w, h);
    let u_coarse = run_strang_rd(0.02, t_end, w, h);
    let u_fine = run_strang_rd(0.01, t_end, w, h);
    let err_coarse: f64 = u_coarse
        .iter()
        .zip(&u_ref)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let err_fine: f64 = u_fine
        .iter()
        .zip(&u_ref)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    let order = (err_coarse / err_fine).log2();
    assert!(
        order > 1.9,
        "Strang RK2 expected order ~2.0, got {order} (err_coarse={err_coarse}, err_fine={err_fine})"
    );
}

#[test]
fn fourier_cahn_hilliard_grows_high_spinodal_modes_above_two_thirds_cutoff() {
    let (n, dx, mobility, kappa, dt) = (16_usize, 1.0_f64, 1.0_f64, 0.05_f64, 0.005_f64);
    let m = 6_usize; // 3 * 6 = 18 >= 16 (above Orszag 2/3 cutoff), k^2 ~ 5.55 < 1/kappa = 20
    let k = core::f64::consts::TAU * (m as f64) / ((n as f64) * dx);
    let amp0 = 1e-3;
    let mut phi1: Vec<f64> = (0..n).map(|x| amp0 * (k * (x as f64) * dx).cos()).collect();
    let stepper = SemiImplicitFourierStepper::new_2d(dx, dx);
    let mut scratch = vec![0.0_f64; SemiImplicitFourierStepper::scratch_len_2d(n, n)];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    let mut rng = OxidizeRng::new(42);

    let steps = 5;
    for _ in 0..steps {
        stepper.step_cahn_hilliard_1d(&mut phi1, mobility, kappa, 0.0, dt, &mut ws, &mut rng);
    }
    let expected_factor =
        ((1.0 + dt * mobility * k * k) / (1.0 + dt * mobility * kappa * k.powi(4))).powi(steps);
    let mut spec1 = vec![0.0_f64; 2 * n];
    for i in 0..n {
        spec1[2 * i] = phi1[i];
    }
    fft_1d_inplace(&mut spec1, n, false);
    let amp1 = (spec1[2 * m].hypot(spec1[2 * m + 1])) / (0.5 * (n as f64));
    assert!(
        amp1 > amp0,
        "high spinodal mode failed to grow: {amp0} -> {amp1}"
    );
    assert!(
        ((amp1 / amp0) - expected_factor).abs() / expected_factor < 1e-4,
        "1D growth factor mismatch: got {}, expected {expected_factor}",
        amp1 / amp0
    );

    let mut phi2 = vec![0.0_f64; n * n];
    for y in 0..n {
        for x in 0..n {
            phi2[flatten_2d_index(x, y, n)] = amp0 * (k * (x as f64) * dx).cos();
        }
    }
    for _ in 0..steps {
        stepper.step_cahn_hilliard_2d(&mut phi2, n, n, mobility, kappa, 0.0, dt, &mut ws, &mut rng);
    }
    let mut spec2 = vec![0.0_f64; 2 * n * n];
    let mut col = vec![0.0_f64; 2 * n];
    for i in 0..n * n {
        spec2[2 * i] = phi2[i];
    }
    fft_2d_inplace(&mut spec2, n, n, &mut col, false);
    let amp2 = spec2[2 * m].hypot(spec2[2 * m + 1]) / (0.5 * ((n * n) as f64));
    assert!(
        ((amp2 / amp0) - expected_factor).abs() / expected_factor < 1e-4,
        "2D growth factor mismatch: got {}, expected {expected_factor}",
        amp2 / amp0
    );
}

fn nyquist_power_1d(field: &[f64], spec: &mut [f64]) -> f64 {
    let n = field.len();
    for i in 0..n {
        spec[2 * i] = field[i];
        spec[2 * i + 1] = 0.0;
    }
    fft_1d_inplace(spec, n, false);
    let re = spec[2 * (n / 2)];
    let im = spec[2 * (n / 2) + 1];
    re * re + im * im
}

#[test]
fn edwards_wilkinson_boltzmann_equipartition_matches_theory_at_nyquist() {
    let (n, dx, nu, d_noise, dt_ew) = (8_usize, 0.5_f64, 0.5, 0.25, 0.2);
    let stepper = SemiImplicitFourierStepper::new_1d(dx);
    let mut scratch = vec![0.0_f64; SemiImplicitFourierStepper::scratch_len_1d(n)];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    let mut rng = OxidizeRng::new(0xB017_23A4_0000_0007);
    let k_nyq = core::f64::consts::PI / dx;

    let mut h = vec![0.0_f64; n];
    let mut spec = vec![0.0_f64; 2 * n];
    for _ in 0..400 {
        stepper.step_edwards_wilkinson_1d(&mut h, nu, d_noise, dt_ew, &mut ws, &mut rng);
    }
    let samples = 4000_usize;
    let mut sum_nyq = 0.0;
    for _ in 0..samples {
        stepper.step_edwards_wilkinson_1d(&mut h, nu, d_noise, dt_ew, &mut ws, &mut rng);
        sum_nyq += nyquist_power_1d(&h, &mut spec);
    }
    let var_nyq = sum_nyq / (samples as f64);
    let expected = (d_noise / (nu * k_nyq * k_nyq)) * ((n as f64) / dx);
    assert!(
        (var_nyq - expected).abs() / expected < 0.15,
        "EW Nyquist variance mismatch: got {var_nyq}, expected {expected}"
    );
}

#[test]
fn cahn_hilliard_boltzmann_equipartition_matches_theory_at_nyquist() {
    let (n, dx, mobility, kappa, mobility_temp, dt_ch) = (8_usize, 0.5_f64, 0.2, 1.0, 1e-5, 0.05);
    let stepper = SemiImplicitFourierStepper::new_1d(dx);
    let mut scratch = vec![0.0_f64; SemiImplicitFourierStepper::scratch_len_1d(n)];
    let mut ws = ScalarWorkspace::new(&mut scratch);
    let mut rng = OxidizeRng::new(0xB017_23A4_0000_0011);
    let k_nyq = core::f64::consts::PI / dx;

    let mut phi = vec![0.0_f64; n];
    let mut spec = vec![0.0_f64; 2 * n];
    for _ in 0..400 {
        stepper.step_cahn_hilliard_1d(
            &mut phi,
            mobility,
            kappa,
            mobility_temp,
            dt_ch,
            &mut ws,
            &mut rng,
        );
    }
    let samples = 4000_usize;
    let mut sum_nyq = 0.0;
    for _ in 0..samples {
        stepper.step_cahn_hilliard_1d(
            &mut phi,
            mobility,
            kappa,
            mobility_temp,
            dt_ch,
            &mut ws,
            &mut rng,
        );
        sum_nyq += nyquist_power_1d(&phi, &mut spec);
    }
    let var_nyq = sum_nyq / (samples as f64);
    let expected = ((mobility_temp / mobility) / (kappa * k_nyq * k_nyq - 1.0)) * ((n as f64) / dx);
    assert!(
        (var_nyq - expected).abs() / expected < 0.15,
        "Cahn-Hilliard Nyquist variance mismatch: got {var_nyq}, expected {expected}"
    );
}

#[test]
fn split_step_and_updated_steppers_zero_alloc_under_verified_allocator() {
    let (w, h) = (8_usize, 8_usize);
    let ops = StencilOperators::new_2d(StepSize(0.5), StepSize(0.5));
    let split = SplitStepSpdeStencilStepper::new(
        ops,
        BoundaryCondition::Dirichlet(0.25),
        SpdeNoiseKind::ConservedFlux {
            mobility_temp: 0.01,
        },
        2,
    );
    let mut owned = OwnedByteArena::with_capacity(
        SplitStepSpdeStencilStepper::scratch_len_2d(w, h) * core::mem::size_of::<f64>(),
    );
    let mut u = [0.25_f64; 64];
    let mut rng = OxidizeRng::new(0x0A11_0C00_1234_5678);

    let ((), metrics) = VerifiedEngine::run_verified(|| {
        let mut ws = owned.as_arena();
        for _ in 0..4 {
            split.step_reaction_diffusion_2d(
                &mut u,
                w,
                h,
                0.1,
                0.005,
                |v| v - v * v * v,
                &mut ws,
                &mut rng,
            );
        }
    });
    assert!(u.iter().all(|v| v.is_finite()));
    assert_eq!(u[0], 0.25);
    assert!(metrics.function_calls > 0);
}
