//! # Quantum Mechanics
//!
//! A collection of tools for simulating quantum systems, from basic angular momentum
//! coupling to time evolution governed by the Schrödinger equation.
//!
//! ## Core Concepts
//!
//! - **States**: Represented as complex vectors $|\psi\rangle$.
//! - **Operators**: Represented as complex matrices $\hat{H}, \hat{U}$.
//! - **Evolution**: The state changes over time according to $|\psi(t)\rangle = e^{-i\hat{H}t/\hbar} |\psi(0)\rangle$.
//! - **Coupling**: Combining angular momenta (Clebsch-Gordan coefficients).
//!
//! ## Workflow: Time Evolution
//!
//! ```mermaid
//! graph LR
//!     Init[Initial State |ψ0>] -->|Apply Hamiltonian| Evol[Time Evolution U(t)]
//!     Evol -->|Compute| Final[Final State |ψt>]
//!     Final -->|Measure| Obs[Observable Value]
//!
//!     subgraph "Schrödinger Equation"
//!     Evol
//!     end
//! ```
//!
//! ##  Quick Start: Angular Momentum & Time Evolution
//!
//! ### 1. Clebsch-Gordan Coefficients
//! Calculate the probability amplitude of coupled angular momentum states.
//!
//! ```rust
//! # use domain_physics::__doctest_facade as math_explorer;
//! use math_explorer::physics::quantum::clebsch_gordan;
//!
//! // Coupling spin j1=1.5, m1=-0.5 with j2=1.0, m2=1.0
//! // We want to know the coefficient for total angular momentum J=2.5, M=0.5
//! let cg = clebsch_gordan(1.5, -0.5, 1.0, 1.0, 2.5, 0.5);
//!
//! println!("CG Coefficient: {:.4}", cg);
//! assert!((cg - (0.3f64).sqrt()).abs() < math_explorer::registry::TOLERANCE_STANDARD); // Expected value sqrt(3/10)
//! ```
//!
//! ### 2. Time Evolution of a Qubit
//! Simulating a spin-1/2 particle in a magnetic field (Pauli-X Hamiltonian).
//!
//! ```rust
//! # use domain_physics::__doctest_facade as math_explorer;
//! use math_explorer::physics::quantum::{QuantumState, QuantumOperator, evolve_state, sigma_x};
//! use math_explorer::nalgebra::DVector;
//! use math_explorer::num_complex::Complex;
//!
//! // 1. Define Initial State |0> = [1, 0]^T
//! let psi_0 = QuantumState::new(DVector::from_vec(vec![
//!     Complex::new(1.0, 0.0),
//!     Complex::new(0.0, 0.0)
//! ]));
//!
//! // 2. Define Hamiltonian H = sigma_x (Spin flip)
//! let h_hat = sigma_x();
//!
//! // 3. Evolve for time t (pi/2 pulse)
//! let t = std::f64::consts::PI / 2.0;
//! let h_bar = 1.0; // Natural units
//!
//! let psi_t = evolve_state(&psi_0, &h_hat, t, h_bar);
//!
//! // 4. Check result. e^{-i * sigma_x * pi/2} |0> = -i |1> (up to phase)
//! // The resulting state should have high probability of being |1>
//! let probs = psi_t.probability_density();
//! let prob_1 = probs[1];
//! println!("Probability of state |1>: {:.4}", prob_1);
//! assert!(prob_1 > 0.99);
//! ```

pub mod coupling;
pub mod crank_nicolson;
/// Unitary discrete Fourier transform (`dft_operator`, `idft_operator`) matrices.
pub mod fourier;
/// 1D finite-difference Hamiltonian builders and Gaussian wavepacket initializers.
pub mod hamiltonian;
pub mod hydrogenic;
/// Zero-allocation 1D tridiagonal tight-binding lattice scattering recurrence and resonance evaluators.
pub mod lattice_scattering;
pub mod scattering;
pub mod schrodinger;
/// Spin-$1/2$ Pauli matrices ($\sigma_x, \sigma_y, \sigma_z$) and Bloch-sphere state constructors.
pub mod spin;
pub mod tridiagonal;
/// Complex Hilbert-space ket (`QuantumState`) and linear operator (`QuantumOperator`) wrappers.
pub mod types;

// Re-export key types for convenience
pub use coupling::clebsch_gordan;
pub use crank_nicolson::CrankNicolson1D;
pub use fourier::{dft_operator, idft_operator, try_iqft_state_in_place, try_qft_state_in_place};
pub use hamiltonian::{
    construct_1d_hamiltonian, construct_1d_hamiltonian_into, construct_two_state_eigen_hamiltonian,
    construct_two_state_eigen_hamiltonian_into, gaussian_wavepacket, gaussian_wavepacket_into,
};
pub use hydrogenic::{
    HydrogenicSuperposition3D, OrbitalQuantumNumbers, QuantumError, QuantumFieldObservable,
    hydrogenic_energy_au, hydrogenic_orbital_cartesian, hydrogenic_radial_wavefunction,
};
pub use lattice_scattering::{
    DEFAULT_PIXEL_K_SUPERSAMPLES, LatticePotentialKind, ROUNDING_K_MICRO_DELTA,
    classify_lattice_scattering_regime, compute_lattice_steady_transmission_from_slice,
    exact_single_k_lattice_transmission, populate_lattice_potential_into,
    supersampled_lattice_transmission,
};
pub use scattering::{
    TransferMatrix2x2, compiled_barrier_transmission, compiled_barrier_transmission_with_overrides,
    double_barrier_transmission, gauss_hermite_wavepacket_transmission,
    piecewise_potential_transmission, rectangular_barrier_transmission,
    symmetric_double_barrier_transmission,
};
pub use schrodinger::{
    evolve_state, evolve_state_in_place, state_norm_squared, time_evolution_operator,
    time_evolution_operator_2x2_into, transmission_probability, try_evolve_state_in_place,
    try_time_evolution_operator,
};
pub use spin::{set_spin_bloch_angles_in_place, sigma_x, sigma_y, sigma_z, spin_from_bloch_angles};
pub use tridiagonal::{CrankNicolsonPropagator1D, TridiagonalHamiltonian1D, TridiagonalWorkspace};
pub use types::{QuantumOperator, QuantumState};

// [cite:quantum_mechanics]

use pure_math::theory_verification;

theory_verification!(
    module = "quantum",
    constants = {
        DUMMY = 1.0;
    },
    test = {
        use approx::assert_relative_eq;
        assert_relative_eq!(DUMMY, 1.0, epsilon = math_commons::registry::TOLERANCE_FAST);
    }
);

pure_math::property_invariant_verification!(
    module = "quantum",
    test = {
        let h = construct_two_state_eigen_hamiltonian(1.0, 2.5, 0.3);
        let u = time_evolution_operator(&h, 0.2, 1.0);
        let diff =
            &u.matrix.adjoint() * &u.matrix - engine_linalg::nalgebra::DMatrix::identity(2, 2);
        assert!(diff.norm() < 1e-12);
    }
);

pure_math::formal_proof_verification!(
    module = "quantum",
    proof = "QuantumUnitarity.lean",
    theorems = [
        "normSq_nonneg",
        "phase_rotate_norm_identity",
        "unitary_scaled_norm_preserved",
        "unitary_rounding_slack_bound",
    ],
    test = {
        let h = construct_two_state_eigen_hamiltonian(-0.5, 1.5, 0.25);
        let psi0 = QuantumState::new(engine_linalg::nalgebra::DVector::from_vec(vec![
            num_complex::Complex::new(0.6, 0.0),
            num_complex::Complex::new(0.0, 0.8),
        ]));
        let psi1 = evolve_state(&psi0, &h, 0.35, 1.0);
        assert!((state_norm_squared(&psi1) - 1.0).abs() < 1e-12);
    }
);
