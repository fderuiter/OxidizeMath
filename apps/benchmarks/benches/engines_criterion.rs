//! Criterion wall-clock benchmarks across all six Tier 2 numerical engine crates.

#![cfg(not(target_arch = "wasm32"))]

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use oxidizemath::engine_diffeq::{OdeSystem, Rk4Stepper};
use oxidizemath::engine_linalg::{lu_factor_in_place, lu_solve_factored};
use oxidizemath::engine_pde::{BoundaryCondition, CrankNicolsonStepper};
use oxidizemath::engine_spectral::radix2::try_fft_radix2_interleaved_inplace;
use oxidizemath::engine_symbolic::{poly_derivative_into, poly_eval_horner};
use oxidizemath::fit::{FitModel, fit_model};
use oxidizemath::math_memory::OwnedByteArena;
use oxidizemath::registry::TOLERANCE_STANDARD;
use std::hint::black_box;

struct Harmonic;

impl OdeSystem<f64> for Harmonic {
    fn state_dim(&self) -> usize {
        2
    }

    fn rhs(&self, _t: f64, state: &[f64], out: &mut [f64]) {
        out[0] = state[1];
        out[1] = -state[0];
    }
}

fn bench_linalg_and_opt(c: &mut Criterion) {
    let mut group = c.benchmark_group("tier2_engines_core");

    let a_orig = [
        4.0_f64, 1.0, 0.5, 0.2, 1.0, 5.0, 0.8, 0.3, 0.5, 0.8, 6.0, 0.4, 0.2, 0.3, 0.4, 7.0,
    ];
    let rhs = [1.0_f64, 2.0, 3.0, 4.0];
    group.bench_function("engine_linalg_lu_4x4", |b| {
        b.iter(|| {
            let mut lu = black_box(a_orig);
            let mut pivots = [0_usize; 4];
            let mut x = [0.0_f64; 4];
            lu_factor_in_place(&mut lu, 4, &mut pivots, TOLERANCE_STANDARD).unwrap();
            lu_solve_factored(&lu, 4, &pivots, &rhs, &mut x).unwrap();
            black_box(x)
        })
    });

    let pts: Vec<[f64; 2]> = (0..32)
        .map(|i| {
            let x = i as f64;
            [x, 2.5 * x + 1.0]
        })
        .collect();
    group.bench_function("engine_opt_linear_fit_32", |b| {
        b.iter(|| fit_model(black_box(&pts), FitModel::Linear, false).unwrap())
    });

    group.finish();
}

fn bench_diffeq_pde_spectral_symbolic(c: &mut Criterion) {
    let mut group = c.benchmark_group("tier2_engines_solvers");

    let sys = Harmonic;
    let rk4 = Rk4Stepper::new();
    let mut rk4_ws = OwnedByteArena::with_capacity(Rk4Stepper::scratch_len(2) * 16 + 256);
    group.bench_function("engine_diffeq_rk4_20steps", |b| {
        b.iter(|| {
            let mut y = black_box([1.0_f64, 0.0]);
            for i in 0..20 {
                rk4.try_step(&sys, (i as f64) * 0.01, 0.01, &mut y, &mut rk4_ws)
                    .unwrap();
            }
            black_box(y)
        })
    });

    let cn = CrankNicolsonStepper::try_new(TOLERANCE_STANDARD, 200).unwrap();
    let mut pde_ws = OwnedByteArena::with_capacity(32 * 64 + 1024);
    let init_u: Vec<f64> = (0..32)
        .map(|i| ((i as f64) * std::f64::consts::PI / 31.0).sin())
        .collect();
    group.bench_function("engine_pde_heat_1d_32", |b| {
        b.iter_batched(
            || init_u.clone(),
            |mut u| {
                cn.step_1d(
                    black_box(&mut u),
                    0.1,
                    0.1,
                    0.01,
                    BoundaryCondition::Dirichlet(0.0),
                    &mut pde_ws,
                )
                .unwrap();
                black_box(u[16])
            },
            BatchSize::SmallInput,
        )
    });

    let mut fft_orig = vec![0.0_f64; 128];
    for i in 0..64 {
        fft_orig[2 * i] = ((i as f64) * 0.25).sin();
    }
    group.bench_function("engine_spectral_fft_64", |b| {
        b.iter_batched(
            || fft_orig.clone(),
            |mut buf| {
                try_fft_radix2_interleaved_inplace(black_box(&mut buf), 64, false).unwrap();
                black_box(buf[0])
            },
            BatchSize::SmallInput,
        )
    });

    let poly = [1.0_f64, -2.0, 3.0, -4.0, 5.0, 1.5];
    group.bench_function("engine_symbolic_poly_horner", |b| {
        b.iter(|| {
            let mut dp = [0.0_f64; 5];
            let len = poly_derivative_into(black_box(&poly), &mut dp, TOLERANCE_STANDARD).unwrap();
            black_box((poly_eval_horner(&poly, 1.75), len))
        })
    });

    group.finish();
}

mod bench_group {
    use super::{bench_diffeq_pde_spectral_symbolic, bench_linalg_and_opt, criterion_group};
    criterion_group!(
        benches,
        bench_linalg_and_opt,
        bench_diffeq_pde_spectral_symbolic
    );
}

criterion_main!(bench_group::benches);
