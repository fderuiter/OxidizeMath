# Domain Quantum

![Maturity: Validated](https://img.shields.io/badge/maturity-Validated%20(Certified%20Quantum)-0969da.svg)

Quantum mechanics, high-energy relativistic physics, nuclear models, solid-state superconductivity, and Standard Model phenomenology.

> **Maturity Tier:** Crate `Validated` — `Certified` modules (`quantum`), `Validated` solvers (`high_energy`, `standard_model`), and `Experimental` prototypes (`nuclear`, `solid_state`).

## 1. Overview & Architecture

The `domain_quantum` crate provides micro-scale and relativistic computational physics kernels—spanning non-relativistic quantum mechanics, condensed-matter band/BCS models, nuclear binding and decay kinetics, general-relativistic geodesics and jet beaming, and Standard Model phenomenology.

### Module Structure

- **`quantum`**: Quantum state evolution, Crank-Nicolson 1D tunneling, Clebsch-Gordan coupling coefficients, hydrogenic 3D superpositions, and Schrödinger wave equation solvers.
- **`high_energy`**: Schwarzschild, equatorial Kerr, and Morris-Thorne spacetime metrics, zero-allocation stack-based geodesic ray/plunge bundles (`SchwarzschildGeodesicBundle`), Lorentz boosts, relativistic twin-jet Doppler beaming, shock compression, and Li & Ma gamma-ray detection significance (`evaluate_jet_knot_observables`).
- **`nuclear`**: Liquid drop model nuclear binding energies, shell model magic numbers, and radioactive decay kinetics.
- **`solid_state`**: Crystal lattice geometries, reciprocal space, electronic band structures, finite-temperature `IsotropicBCSModel` & `BcsGapSolver` superconductivity, Bogoliubov quasiparticle coherence factors, Dynes-broadened NIS tunneling conductance, Debye phonons, Thomas-Fermi/Yukawa screening, Fröhlich vertices, and Heisenberg magnons.
- **`standard_model`**: Elementary particles, Higgs symmetry breaking, CKM/PMNS mixing, and electroweak/QCD running couplings.

---

## 2. Developer Instructions

### Tracing Schwarzschild Geodesics and Relativistic Jet Doppler Beaming

Advance pre-allocated null lensing fans and sub-ISCO plunges alongside coupled shock-compressed jet beaming and Li & Ma significance:

```rust
# use domain_quantum::__doctest_facade as math_explorer;
# #[global_allocator]
# static ALLOC: verified_engine::allocator::VerifiedAllocator =
#     verified_engine::allocator::VerifiedAllocator;
use math_explorer::physics::high_energy::{
    JetKnotConfig, SchwarzschildGeodesicBundle, evaluate_jet_knot_observables,
};

let mut bundle = SchwarzschildGeodesicBundle::new(1.0, 8, 128)?;
bundle.seed_photon_lensing_fan(8, 2.60, 17.45, 0.8);
let _ = bundle.step_n_verified(0.01, 4_000);
assert!(bundle.max_killing_drift() < 1.0e-6);

let obs = evaluate_jet_knot_observables(&JetKnotConfig {
    bulk_beta: 0.9,
    viewing_angle_rad: 15.0_f64.to_radians(),
    disk_r_over_rs: 3.0,
    disk_inclination_rad: 90.0_f64.to_radians(),
    electron_index_p: 2.4,
    electron_gamma: 1.0e3,
    upstream_u_b: 1.0e-3,
    adiabatic_index: 4.0 / 3.0,
    intrinsic_signal_counts: 1.0,
    background_counts_off: 40.0,
    exposure_ratio: 1.0,
})?;
assert!((obs.jet_flux_asymmetry - 18_855.15).abs() < 0.1);
# Ok::<(), math_explorer::error::HighEnergyError>(())
```

### Solving Finite-Temperature BCS Gaps

Evaluate finite-temperature Cooper-pair energy gaps, universal weak-coupling $2\Delta(0)/(k_B T_c) \approx 3.528$ scaling, and Dynes-broadened NIS tunneling conductance:

```rust
# use domain_quantum::__doctest_facade as math_explorer;
use math_explorer::physics::solid_state::bcs::{
    BcsGapSolver, IsotropicBCSModel, nis_tunneling_conductance,
};
use math_explorer::physics::solid_state::types::{ElectronVolts, Kelvin};

let cutoff = 0.024;
let d_xi = (2.0 * cutoff) / 160.0;
let levels: Vec<f64> = (0..160).map(|i| -cutoff + (i as f64 + 0.5) * d_xi).collect();
let model = IsotropicBCSModel::new(levels, 0.30 * d_xi, cutoff).unwrap();
let solver = BcsGapSolver::new().with_tolerance(1e-11).with_max_iterations(250);

let tc = model.critical_temperature().unwrap();
let delta_0 = solver.solve(&model, ElectronVolts::new(0.0)).unwrap();
let ratio = (2.0 * delta_0.as_f64()) / tc.thermal_energy_ev().as_f64();
assert!((ratio - 3.528).abs() < 0.06);

let normal = model.with_temperature(Kelvin::new(tc.as_f64() + 1.0));
let delta_above = solver.solve(&normal, ElectronVolts::new(0.0)).unwrap();
assert_eq!(delta_above.as_f64(), 0.0);
let g_normal = nis_tunneling_conductance(
    ElectronVolts::new(0.0),
    delta_above,
    ElectronVolts::new(4e-5),
    Kelvin::new(tc.as_f64() + 1.0),
)
.unwrap();
assert!((g_normal - 1.0).abs() < 1e-12);
```

---

## 3. Ecosystem Integration

Models from `domain_quantum` are re-exported under `oxidizemath::physics` and `math_explorer::physics` (behind the `quantum` Cargo feature) and visualized interactively in `math_explorer_gui`. They utilize runtime safety gates from `verified_engine` to enforce zero-allocation stepping during continuous simulation rendering.
