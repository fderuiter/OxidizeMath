//! Example target for bench rk4 alloc.
#![cfg_attr(not(target_arch = "wasm32"), allow(clippy::disallowed_methods))]
mod common;
use oxidizemath::pure_math::analysis::ode::{SliceOdeSystem, TiledRungeKutta4};
use std::time::Instant;

struct BenchmarkSystem;

impl SliceOdeSystem for BenchmarkSystem {
    #[inline]
    fn derivative_slice(&self, _t: f64, _offset: usize, state: &[f64], out: &mut [f64]) {
        for (o, &i) in out.iter_mut().zip(state.iter()) {
            *o = -i;
        }
    }
}

fn main() {
    let io = common::ExampleIo::from_args();
    let smoke = std::env::var("MATH_EXPLORER_SMOKE")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let (size, steps) = if smoke {
        (10_000, 10)
    } else {
        (1_000_000, 100)
    };
    let system = BenchmarkSystem;
    let mut state = vec![1.0_f64; size];
    let solver = TiledRungeKutta4::new();

    // Warmup
    for _ in 0..2 {
        solver.step_slice(&system, 0.0, &mut state, 0.01);
    }

    let start = Instant::now();
    let dt = 0.01;

    for _ in 0..steps {
        solver.step_slice(&system, 0.0, &mut state, dt);
    }

    let duration = start.elapsed();
    println!("Time for {} steps of size {}: {:?}", steps, size, duration);
    io.finish("bench_rk4_alloc", serde_json::json!({ "status": "ok" }));
}
