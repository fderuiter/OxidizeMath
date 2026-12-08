//! Zero-allocation verification tests for domain_physics TimeStepper implementations.

#[global_allocator]
static TEST_ALLOCATOR: verified_engine::allocator::VerifiedAllocator =
    verified_engine::allocator::VerifiedAllocator;

use domain_physics::physics::chaos::lorenz::{LorenzBuilder, LorenzState};
use domain_physics::physics::fluid_dynamics::conservation::Euler as InviscidEuler;
use domain_physics::physics::fluid_dynamics::potential_flow::{PotentialFlowField, UniformFlow};
use domain_physics::physics::fluid_dynamics::solver::{FluidParticleSystem, PotentialTracerSystem};
use domain_physics::physics::fluid_dynamics::types::{
    FlowState, FluidProperties, SpatialGradients,
};
use domain_physics::physics::mri::bloch::BlochSimulator;
use engine_linalg::nalgebra::{Matrix3, Vector2, Vector3};
use pure_math::pure_math::analysis::ode::{RungeKutta4, TimeStepper};
use verified_engine::engine::VerifiedEngine;

#[test]
fn test_physics_time_steppers_zero_alloc_under_verified_engine() {
    let mut bloch = BlochSimulator::new(Vector3::new(1.0, 0.0, 0.0), 1.0);
    bloch.set_b_field(Vector3::new(0.0, 0.0, 1.5));
    bloch.set_relaxation(0.8, 0.1);
    let mut bloch_rk4 = RungeKutta4::new(&bloch.magnetization);

    let mut lorenz = LorenzBuilder::new().build(LorenzState::new(1.0, 1.0, 1.0));
    let mut lorenz_rk4 = RungeKutta4::new(&lorenz.state.vec);

    let props = FluidProperties::water();
    let grads = SpatialGradients::new(
        Matrix3::zeros(),
        Vector3::new(-1.0, 0.0, 0.0),
        Vector3::zeros(),
    );
    let mut particle = FluidParticleSystem::new(
        &props,
        InviscidEuler,
        grads,
        Vector3::new(0.0, -9.81, 0.0),
        FlowState::new(Vector3::new(1.0, 0.0, 0.0), 101_325.0),
    );
    let mut particle_rk4 = RungeKutta4::new(&particle.state);

    let mut field = PotentialFlowField::new();
    field.add(Box::new(UniformFlow::new(2.0, 0.0)));
    let mut tracer = PotentialTracerSystem::new(&field, Vector2::new(-1.0, 0.5), 50.0);
    let mut tracer_rk4 = RungeKutta4::new(&tracer.position);

    VerifiedEngine::run_verified(|| {
        for _ in 0..8 {
            bloch.step(1e-4);
            bloch.step_with(&mut bloch_rk4, 1e-4);
            lorenz.step(0.01);
            lorenz.step_with(&mut lorenz_rk4, 0.01);
            particle.step(0.01);
            particle.step_with(&mut particle_rk4, 0.01);
            tracer.step(0.01);
            tracer.step_with(&mut tracer_rk4, 0.01);
        }
    });

    assert!(bloch.magnetization.iter().all(|v| v.is_finite()));
    assert!(lorenz.state.vec.iter().all(|v| v.is_finite()));
    assert!(particle.state.velocity.iter().all(|v| v.is_finite()));
    assert!(tracer.position.x > -1.0 && tracer.position.y.is_finite());
}
