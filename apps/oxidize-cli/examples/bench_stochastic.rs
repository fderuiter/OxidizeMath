//! Example target for bench stochastic.
mod common;
use oxidizemath::epidemiology::compartmental::SIRModel;
use oxidizemath::epidemiology::stochastic::GillespieSolver;
use oxidizemath::rng::OxidizeRng;
use oxidizemath::verified_engine::engine::VerifiedEngine;

#[global_allocator]
static ALLOCATOR: oxidizemath::verified_engine::allocator::VerifiedAllocator =
    oxidizemath::verified_engine::allocator::VerifiedAllocator;

fn main() {
    let io = common::ExampleIo::from_args();
    let smoke = std::env::var("MATH_EXPLORER_SMOKE")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let (warmup, steps) = if smoke { (10, 1_000) } else { (100, 500_000) };
    println!("Benchmarking Gillespie Solver with {} steps...", steps);

    // Setup
    let rng = OxidizeRng::default();
    let mut solver = GillespieSolver::new(rng);

    // Large population to prevent extinction early
    let n = 1_000_000.0;
    let i0 = 1000.0;
    let model = SIRModel::new(n, i0, 2.0, 0.1).unwrap();
    let mut state = *model.state();

    // Warmup
    for _ in 0..warmup {
        solver.step(&model, &mut state).unwrap();
    }

    // Reset state for actual bench
    state = *model.state();
    let rng = OxidizeRng::default();
    solver = GillespieSolver::new(rng);

    let (_, metrics) = VerifiedEngine::run_verified(|| {
        for _ in 0..steps {
            let dt = solver.step(&model, &mut state).unwrap();
            if dt.is_infinite() {
                println!("Simulation ended early (extinction)!");
                break;
            }
        }
    });

    println!("Deterministic Metrics:");
    println!("{:#?}", metrics);
    io.finish("bench_stochastic", serde_json::json!({ "status": "ok" }));
}
