#![cfg_attr(any(), verified(opt_out = "tests"))]

mod ai_and_applied;
#[cfg(target_arch = "wasm32")]
mod applied_wasm_tests;
mod biology;
#[cfg(all(target_arch = "wasm32", feature = "pure_math"))]
mod hyperbolic_geometry_wasm_tests;
#[cfg(all(target_arch = "wasm32", feature = "physics"))]
mod optics_wasm_tests;
mod physics;
mod pure_math;
#[cfg(all(target_arch = "wasm32", feature = "physics"))]
mod relativity_wasm_tests;
#[cfg(all(target_arch = "wasm32", feature = "pure_math"))]
mod stochastic_processes_wasm_tests;
