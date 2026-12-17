# Domain Medical Physics

![Maturity: Certified](https://img.shields.io/badge/maturity-Certified-1a7f37.svg)

Clinical radiation dosimetry, optical/radar respiratory motion tracking, and MRI Bloch-equation spin dynamics and k-space reconstruction.

> **Maturity Tier:** Crate `Certified` — `Certified` modules (`medical`, `mri`).

## 1. Overview & Architecture

The `domain_medical_physics` crate provides clinical imaging and radiation therapy simulation kernels with strict zero-allocation stepping and typed error diagnostics.

### Module Structure

- **`medical`**: Hounsfield-unit tissue calibration, radiotherapy dose/fluence calculation, pencil-beam optimization, optical respiratory motion tracking, and radar gating.
- **`mri`**: Bloch equation magnetic resonance spin simulators, RF pulse excitations, proton Boltzmann polarization ratios, and FFT-based k-space MRI reconstruction.

---

## 2. Developer Instructions

### Simulating Magnetic Resonance Spin Dynamics

Initialize a `BlochSimulator` and advance magnetization vectors under a static magnetic field with $T_1$/$T_2$ relaxation:

```rust
# use domain_medical_physics::__doctest_facade as math_explorer;
use math_explorer::engine_linalg::nalgebra::Vector3;
use math_explorer::physics::mri::bloch::BlochSimulator;
use math_explorer::pure_math::analysis::ode::TimeStepper;

let mut bloch = BlochSimulator::new(Vector3::new(1.0, 0.0, 0.0), 1.0);
bloch.set_b_field(Vector3::new(0.0, 0.0, 1.5));
bloch.set_relaxation(0.8, 0.1);
bloch.step(1e-4);
assert!(bloch.magnetization.iter().all(|v| v.is_finite()));
```

---

## 3. Ecosystem Integration

Models from `domain_medical_physics` are re-exported under `oxidizemath::physics` and `math_explorer::physics` (behind the `medical_physics` Cargo feature) and visualized interactively in `math_explorer_gui`. They utilize runtime safety gates from `verified_engine` to enforce zero-allocation stepping during continuous simulation rendering.
