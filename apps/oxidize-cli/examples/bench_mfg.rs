//! Example target for bench mfg.
#![cfg_attr(not(target_arch = "wasm32"), allow(clippy::disallowed_methods))]
mod common;
use oxidizemath::applied::game_theory::mean_field::{
    Density, FixedPointSolver, MFGConfigBuilder, MFGSolver, Position,
};
use std::num::NonZeroUsize;
use std::time::Instant;

fn main() {
    let io = common::ExampleIo::from_args();
    // Large grid to make it slow enough to measure
    // dt must satisfy stability condition: viscosity * dt / dx^2 < 0.5
    // dx = 4.0 / 200 = 0.02. dx^2 = 0.0004.
    // viscosity = 0.1.
    // 0.1 * dt / 0.0004 < 0.5 => dt < 0.002
    // T = 1.0. dt = 1.0 / nt.
    // 1.0 / nt < 0.002 => nt > 500.
    // Using nt=2000 for extra stability margin (dt=0.0005, ratio=0.125).

    let smoke = std::env::var("MATH_EXPLORER_SMOKE")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let (grid_points, time_steps, iterations) = if smoke { (20, 50, 5) } else { (200, 2000, 100) };

    println!(
        "Setting up MFG with nx={}, nt={}, iterations={}...",
        grid_points, time_steps, iterations
    );

    let config = MFGConfigBuilder::new()
        .viscosity(0.1)
        .time_horizon(1.0)
        .grid_points(NonZeroUsize::new(grid_points).unwrap())
        .time_steps(NonZeroUsize::new(time_steps).unwrap())
        .space_bounds(-2.0, 2.0)
        .unwrap()
        .build()
        .unwrap();

    let solver = FixedPointSolver::new(iterations);

    let cost_fn = |p: Position, d: Density| -> f64 { d.0 + p.0 * p.0 };
    let term_fn = |p: Position, _d: Density| -> f64 { p.0 * p.0 };
    let init_dist = |p: Position| -> f64 { (-p.0 * p.0 * 5.0).exp() };

    println!("Starting solve...");
    let start = Instant::now();
    let (u, m) = solver.solve(&config, &cost_fn, &term_fn, &init_dist);
    let duration = start.elapsed();

    println!("Solve completed in {:.2?}", duration);
    println!(
        "Final dimensions: u=({},{}), m=({},{})",
        u.nrows(),
        u.ncols(),
        m.nrows(),
        m.ncols()
    );

    // Simple checksum to ensure optimization doesn't change result
    let u_sum: f64 = u.iter().copied().sum();
    let m_sum: f64 = m.iter().copied().sum();
    println!("Checksums: u_sum={:.6}, m_sum={:.6}", u_sum, m_sum);
    io.finish("bench_mfg", serde_json::json!({ "status": "ok" }));
}
