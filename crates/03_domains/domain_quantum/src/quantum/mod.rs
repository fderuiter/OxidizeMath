#![doc = include_str!("README.md")]

/// Relativistic astrophysics, black-hole spacetime metrics, Lorentz boosts, and synchrotron radiation.
pub mod high_energy;
/// Liquid-drop nuclear binding energy models and radioactive decay kinetics.
pub mod nuclear;
/// Quantum state evolution, hydrogenic orbitals, Clebsch-Gordan coupling, and Crank-Nicolson propagation.
#[allow(clippy::module_inception)]
pub mod quantum;
/// Crystal lattices, electronic band structure, finite-temperature BCS superconductivity, and quasiparticles.
pub mod solid_state;
/// Standard Model running couplings, renormalization group beta functions, and Higgs potential solvers.
pub mod standard_model;

/// Error types for quantum, nuclear, solid-state, high-energy, and Standard Model modules.
pub use crate::error;
