# `domain_medicine`

Tier 3 vertical domain crate (`crates/03_domains/domain_medicine`) providing verified clinical biostatistics, hierarchical endpoint inference, pharmacokinetic compartment modeling, and cortical neuroimaging solvers for OxidizeMath.

## 1. Overview & Architecture

`domain_medicine` sits at Tier 3 (`03_domains`) in OxidizeMath's strict five-tier downward DAG (`apps -> 04_bindings -> 03_domains -> 02_engines -> 01_pure -> 00_foundation`). It delegates closed-loop nonlinear state estimation to `#![no_std]` `engine_diffeq::ekf::FastEkf`, routes all statistical distributions through pure-Rust `pure_math` special functions without `statrs`, depends on zero direct `nalgebra`, `rustfft`, or `statrs` crates, and is re-exported to consumers through `oxidizemath::medicine` (and compatibility shims under `oxidizemath::applied`).

### Modules

- `medicine::clinical_trials`: Randomized trial design, stratified allocation, sample-size and power analysis, Kaplan-Meier survival estimation, and Mantel-Haenszel log-rank testing.
- `medicine::win_ratio`: Finkelstein-Schoenfeld and Pocock hierarchical composite endpoint Win Ratio U-statistics, net benefit, and asymptotic variance/confidence intervals.
- `medicine::pharmacokinetics`: One- and two-compartment oral/IV dosing kinetics, multi-dose superposition regimens, and closed-loop EKF pharmacokinetic digital twins.
- `medicine::freesurfer`: FreeSurfer cortical surface parsing, symmetric white-to-pial thickness, spherical registration, and mass-univariate vertex GLM inference.

### Quickstart Example

```rust
# use domain_medicine::__doctest_facade as oxidizemath;
use oxidizemath::medicine::clinical_trials::sample_size::calculate_sample_size_means;

let n_per_group = calculate_sample_size_means(0.05, 0.80, 0.5, 1.0).unwrap();
assert!(n_per_group >= 60);
```

## 2. Developer Instructions

Run the crate's unit and integration test suites:

```bash
cargo test -p domain_medicine --all-targets
```

Run isolated facade verification through `oxidizemath`:

```bash
cargo test -p oxidizemath --no-default-features --features medicine
```

All public mathematical models and solvers follow the 4-part mathematical docstring contract documented in [`docs/math_specs/domain_medicine.md`](../../../docs/math_specs/domain_medicine.md).
