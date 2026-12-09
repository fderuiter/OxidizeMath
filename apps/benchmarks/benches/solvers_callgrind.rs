//! Deterministic Linux `iai-callgrind` instruction-count benchmarks across engines and domains.

#[cfg(all(target_os = "linux", not(test)))]
use iai_callgrind::{library_benchmark, library_benchmark_group, main};
#[cfg(target_os = "linux")]
use oxidizemath::engine_linalg::{lu_factor_in_place, lu_solve_factored};
#[cfg(target_os = "linux")]
use oxidizemath::engine_spectral::radix2::try_fft_radix2_interleaved_inplace;
#[cfg(target_os = "linux")]
use oxidizemath::engine_symbolic::poly_eval_horner;
#[cfg(target_os = "linux")]
use oxidizemath::finance::black_scholes::{BlackScholesParams, black_scholes_merton};
#[cfg(target_os = "linux")]
use oxidizemath::fit::{FitModel, fit_model};
#[cfg(target_os = "linux")]
use oxidizemath::or::inventory::solve_eoq;
#[cfg(target_os = "linux")]
use oxidizemath::physics::quantum::clebsch_gordan;
#[cfg(target_os = "linux")]
use oxidizemath::registry::TOLERANCE_STANDARD;
#[cfg(target_os = "linux")]
use std::hint::black_box;

#[cfg(target_os = "linux")]
#[cfg_attr(not(test), library_benchmark)]
fn iai_engine_linalg_lu() -> [f64; 2] {
    let mut lu = black_box([2.0_f64, 1.0, 5.0, 3.0]);
    let mut pivots = [0_usize; 2];
    let mut x = [0.0_f64; 2];
    lu_factor_in_place(&mut lu, 2, &mut pivots, TOLERANCE_STANDARD).unwrap();
    lu_solve_factored(&lu, 2, &pivots, &[3.0, 8.0], &mut x).unwrap();
    x
}

#[cfg(target_os = "linux")]
#[cfg_attr(not(test), library_benchmark)]
fn iai_engine_opt_fit() -> f64 {
    let pts = black_box([[0.0_f64, 1.0], [1.0, 3.0], [2.0, 5.0], [3.0, 7.0]]);
    fit_model(&pts, FitModel::Linear, false).unwrap().r_squared
}

#[cfg(target_os = "linux")]
#[cfg_attr(not(test), library_benchmark)]
fn iai_engine_spectral_fft() -> f64 {
    let mut buf = black_box([
        1.0_f64, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ]);
    try_fft_radix2_interleaved_inplace(&mut buf, 8, false).unwrap();
    buf[0]
}

#[cfg(target_os = "linux")]
#[cfg_attr(not(test), library_benchmark)]
fn iai_engine_symbolic_poly() -> f64 {
    poly_eval_horner(black_box(&[1.0_f64, 2.0, 3.0, 4.0]), black_box(2.0))
}

#[cfg(target_os = "linux")]
#[cfg_attr(not(test), library_benchmark)]
fn iai_domain_physics_cg() -> f64 {
    clebsch_gordan(black_box(1.5), -0.5, 1.0, 1.0, 2.5, 0.5)
}

#[cfg(target_os = "linux")]
#[cfg_attr(not(test), library_benchmark)]
fn iai_domain_finance_bsm() -> f64 {
    let p = BlackScholesParams::new(100.0, 100.0, 0.05, 0.2, 1.0).unwrap();
    black_scholes_merton(black_box(&p)).call.price
}

#[cfg(target_os = "linux")]
#[cfg_attr(not(test), library_benchmark)]
fn iai_domain_or_eoq() -> f64 {
    solve_eoq(black_box(1000.0), 50.0, 2.0)
        .unwrap()
        .order_quantity
}

#[cfg(all(target_os = "linux", not(test)))]
library_benchmark_group!(
    name = solver_instruction_gates;
    benchmarks =
        iai_engine_linalg_lu,
        iai_engine_opt_fit,
        iai_engine_spectral_fft,
        iai_engine_symbolic_poly,
        iai_domain_physics_cg,
        iai_domain_finance_bsm,
        iai_domain_or_eoq
);

#[cfg(all(target_os = "linux", not(test)))]
main!(library_benchmark_groups = solver_instruction_gates);

#[cfg(all(target_os = "linux", test))]
fn main() {
    let _ = black_box(iai_engine_linalg_lu());
    let _ = black_box(iai_engine_opt_fit());
    let _ = black_box(iai_engine_spectral_fft());
    let _ = black_box(iai_engine_symbolic_poly());
    let _ = black_box(iai_domain_physics_cg());
    let _ = black_box(iai_domain_finance_bsm());
    let _ = black_box(iai_domain_or_eoq());
}

#[cfg(not(target_os = "linux"))]
fn main() {}
