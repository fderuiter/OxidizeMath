//! Example target for bench replicator.
#![cfg_attr(not(target_arch = "wasm32"), allow(clippy::disallowed_methods))]
mod common;
use oxidizemath::pure_math::analysis::ode::RungeKutta4;
use oxidizemath::pure_math::game_theory::evolutionary::ReplicatorDynamics;
use oxidizemath::{DenseMatrix as DMatrix, DenseVector as DVector};
use std::time::Instant;

fn main() {
    let io = common::ExampleIo::from_args();
    // Scenario 2: Small system (N=10), many iterations.
    // This highlights allocation overhead.
    let size = 10;
    println!(
        "Benchmarking ReplicatorDynamics with {} strategies...",
        size
    );

    let mut data = Vec::with_capacity(size * size);
    for i in 0..size {
        for j in 0..size {
            let val = (i as f64 * std::f64::consts::PI + j as f64 * std::f64::consts::E).sin();
            data.push(val);
        }
    }
    let payoff = DMatrix::from_row_slice(size, size, &data);
    let system = ReplicatorDynamics::new(payoff).unwrap();

    let initial_state = DVector::from_element(size, 1.0 / size as f64);

    // Warmup
    let mut deriv_buf = DVector::zeros(size);
    system.derivative_in_place(&initial_state, &mut deriv_buf);

    let smoke = std::env::var("MATH_EXPLORER_SMOKE")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let (iterations, steps) = if smoke {
        (5_000, 100)
    } else {
        (1_000_000, 10_000)
    };
    println!("Running {} derivative calculations...", iterations);

    let start = Instant::now();
    let mut dummy_acc = 0.0;
    for _ in 0..iterations {
        system.derivative_in_place(&initial_state, &mut deriv_buf);
        dummy_acc += deriv_buf[0];
    }
    let duration = start.elapsed();

    println!("Time: {:.2?}", duration);
    println!(
        "Average time per call: {:.2?}",
        duration / iterations as u32
    );
    println!("Dummy: {}", dummy_acc);

    // Benchmarking simulation
    println!("Running long simulation with RK4...");
    let mut solver = RungeKutta4::new(&initial_state);
    let dt = 0.01;
    let time_horizon = steps as f64 * dt;

    let start_sim = Instant::now();
    let (_times, _states) =
        system.simulate_flat_with_strategy(initial_state.clone(), time_horizon, dt, &mut solver);
    let duration_sim = start_sim.elapsed();
    println!("Simulation Time: {:.2?}", duration_sim);
    io.finish("bench_replicator", serde_json::json!({ "status": "ok" }));
}
