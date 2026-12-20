//! Thin GUI compatibility shim re-exporting headless WebGPU `@compute` WGSL kernel emitters
//! from `math_commons::ast::shader_foundry_compute`.

pub use crate::math_commons::ast::shader_foundry_compute::{
    MonteCarloComputeSpec, MonteCarloPayoffKind, OdeRolloutComputeSpec, PdeComputeKinetics,
    PdeStencilComputeSpec, QuantumWaveComputeSpec,
};

/// Emits a bounded 2D reaction-diffusion `@compute @workgroup_size(8, 8, 1)` WGSL kernel.
#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn emit_pde_stencil_compute_wgsl(spec: &PdeStencilComputeSpec) -> Result<String, String> {
    crate::math_commons::ast::shader_foundry_compute::emit_pde_stencil_compute_wgsl(spec)
        .map_err(|e| e.to_string())
}

/// Emits a bounded 1D split-step quantum wavepacket `@compute @workgroup_size(64, 1, 1)` WGSL kernel.
#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn emit_quantum_wave_compute_wgsl(spec: &QuantumWaveComputeSpec<'_>) -> Result<String, String> {
    crate::math_commons::ast::shader_foundry_compute::emit_quantum_wave_compute_wgsl(spec)
        .map_err(|e| e.to_string())
}

/// Emits a bounded batched RK4 ODE rollout `@compute @workgroup_size(64, 1, 1)` WGSL kernel.
#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn emit_ode_rollout_compute_wgsl(spec: &OdeRolloutComputeSpec<'_>) -> Result<String, String> {
    crate::math_commons::ast::shader_foundry_compute::emit_ode_rollout_compute_wgsl(spec)
        .map_err(|e| e.to_string())
}

/// Emits a bounded PCG-seeded Monte Carlo payoff ensemble `@compute @workgroup_size(64, 1, 1)` WGSL kernel.
#[oxidizemath::verified_engine::verified(alloc_ok = "convenience_wrapper")]
pub fn emit_monte_carlo_compute_wgsl(spec: &MonteCarloComputeSpec) -> Result<String, String> {
    crate::math_commons::ast::shader_foundry_compute::emit_monte_carlo_compute_wgsl(spec)
        .map_err(|e| e.to_string())
}
