# OxidizeMath Central Solver Benchmarks

Centralized performance regression suite for the [`oxidizemath`](../../crates/04_bindings/oxidizemath/README.md) Tier 2 numerical engines and Tier 3 scientific domain solvers.

> **Note:** For full workspace architecture, see the [Project Root README](../../README.md) and [System Overview](../../docs/architecture/system_overview.md).

## 1. Overview & Architecture

Isolating `criterion` and Linux `iai-callgrind` in a single internal binary-only workspace crate (`apps/benchmarks`, `has_lib = false`) eliminates manifest churn across the mathematical engine and domain crates while preserving `api_baseline.json` and `wasm32` compilation hygiene.

- **Tier 2 Engine Baselines (`engines_criterion`)**: Measures wall-clock latency across all six Tier 2 engines (`engine_linalg`, `engine_opt`, `engine_diffeq`, `engine_pde`, `engine_spectral`, and `engine_symbolic`).
- **Tier 3 Domain Baselines (`domains_criterion`)**: Measures wall-clock latency across all thirteen Tier 3 domains (`domain_physics`, `domain_biology`, `domain_epidemiology`, `domain_cs`, `domain_engineering`, `domain_ai`, `domain_climate`, `domain_analytics`, `domain_economics`, `domain_finance`, `domain_medicine`, `domain_actuarial`, and `domain_or`).
- **Deterministic Instruction Gates (`solvers_callgrind`)**: Runs Linux `iai-callgrind` Valgrind/Callgrind instruction-count benchmarks for deterministic regression detection in CI.
- **Facade-Only Imports**: Every benchmark consumes solver kernels strictly through `oxidizemath::*`.

## 2. Developer Instructions

### Running Benchmark Test Mode (`check-benches`)

```bash
# Compile and execute all benchmark targets in fast test mode
cargo run -p xtask -- check-benches
```

### Recording & Comparing Criterion Baselines

```bash
# Run Tier 2 engine Criterion benchmarks
cargo bench -p benchmarks --bench engines_criterion -- --save-baseline main

# Run Tier 3 domain Criterion benchmarks
cargo bench -p benchmarks --bench domains_criterion -- --save-baseline main
```

### Running Linux `iai-callgrind` Instruction Benchmarks

Requires `valgrind` and `iai-callgrind-runner` on Linux:

```bash
cargo bench -p benchmarks --bench solvers_callgrind
```
