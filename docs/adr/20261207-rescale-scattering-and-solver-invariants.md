# 20261207: Rescale Quantum Scattering and Enforce Exact Solver Invariants

## Status

Accepted

## Context

Audit of `domain_physics` uncovered silent numerical corruption, panics, algebraic law violations, and heap allocations inside `#[verified]` functions across `physics::quantum` and `physics::stat_mech`:

1. `quantum::scattering` clamped potentials to `[-500, 500]`, mapped `NaN` potentials to `0.0`, and used fixed 12-point Gauss-Hermite nodes that straddled narrow Fabry-Pérot resonances.
2. `CrankNicolsonPropagator1D` stored non-positive `dt`, returned `Ok(())` when `sweep_cayley` failed, and allowed `TridiagonalWorkspace::sweep_cayley` to overwrite `psi` with `NaN`.
3. `schrodinger::time_evolution_operator` panicked on non-square Hamiltonians inside `nalgebra::DMatrix::exp()`.
4. `QuantumOperator::is_hermitian`, `QuantumOperator::expectation_value`, `QuantumOperator::commutator`, `QuantumState` heap constructors, `BoseEinstein::occupancy`, and `SandpileElement::cyclic_subgroup` allocated on the heap under `#[verified]`, risking `VerifiedAllocator` aborts inside `VerifiedEngine::run_verified`.
5. `SpinLattice` wrapped transverse periodic neighbors onto the focal site on `1xN`/`Nx1`/`1x1` grids, panicked on empty grids, and diverged at `0.0 K` between `metropolis_step` and `evolve`.
6. `stat_mech::ensembles` allowed negative temperatures through `temperature <= 0.0 && temperature == 0.0` and underflowed unshifted SI Boltzmann weights at cryogenic temperatures.
7. `SandpileElement::from_stabilized_raw` and `Deserialize` constructed transient non-recurrent elements that violated `Monoid::identity` and `Group::inverse` laws.

## Decision

1. Remove potential clamping in `quantum::scattering`, return `0.0` on non-finite potentials, propagate `(TransferMatrix2x2, log_scale)` accumulators, and replace 12-point Gauss-Hermite with stack-resident adaptive composite Gauss-Kronrod (G7-K15) quadrature split at `k0`.
2. Add a `valid` flag, `is_valid`, and `try_configure_dt` to `CrankNicolsonPropagator1D`, clear `dt()` on invalid steps or singular `dx`, and make `TridiagonalWorkspace::sweep_cayley` solve into scratch before copying to `psi` so `try_evolve_in_place` never mutates `state` on `Err`.
3. Add `try_time_evolution_operator` and guard `time_evolution_operator` to return a `NaN` matrix of matching shape on non-square inputs without panicking.
4. Rewrite `is_hermitian` and `expectation_value` without allocations, add zero-allocation `commutator_into` and `cyclic_subgroup_into`, drop `#[verified]` from heap-allocating constructors/methods, and change `StatMechError::InvalidChemicalPotential::reason` to `&'static str`.
5. Build degree-aware stencils in `SpinLattice` for empty, `1x1`, 1D, and 2D grids and align `0.0 K` acceptance rules across `metropolis_step`, `evolve`, and `GraphSpinSystem`.
6. Reject non-positive temperatures in `stat_mech::ensembles`, shift SI weights by `E_min`, and add log-sum-exp `helmholtz_free_energy_from_energies`.
7. Project `SandpileElement::Deserialize` and `from_stabilized_raw` onto recurrent states and introduce `TransientSandpile<W, H>` for inspecting non-recurrent stabilized configurations.

## Consequences

- All existing `Certified` public signatures in `physics::quantum` are preserved without breaking SemVer lock.
- Additive public APIs and the `Validated`-tier `StatMechError` field update are reflected in `apps/unified_verification/api_baseline/domain_physics.json`.
- Zero new opt-outs are added to `verification_whitelist.toml`.
