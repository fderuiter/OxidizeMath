//! Zero-allocation verification tests for domain_medical_physics TimeStepper implementations.

#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

use domain_medical_physics::medical_physics::mri::bloch::BlochSimulator;
use engine_linalg::nalgebra::Vector3;
use pure_math::pure_math::analysis::ode::{RungeKutta4, TimeStepper};
use verified_engine::engine::VerifiedEngine;

#[test]
fn test_bloch_time_stepper_zero_alloc_under_verified_engine() {
    let mut bloch = BlochSimulator::new(Vector3::new(1.0, 0.0, 0.0), 1.0);
    bloch.set_b_field(Vector3::new(0.0, 0.0, 1.5));
    bloch.set_relaxation(0.8, 0.1);
    let mut bloch_rk4 = RungeKutta4::new(&bloch.magnetization);

    VerifiedEngine::run_verified(|| {
        for _ in 0..8 {
            bloch.step(1e-4);
            bloch.step_with(&mut bloch_rk4, 1e-4);
        }
    });

    assert!(bloch.magnetization.iter().all(|v| v.is_finite()));
}
