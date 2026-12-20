# 20261220 Enforce CLI Solver Contracts and Isolate Criterion Benchmark Allocations

## Status

Accepted

## Context

An audit of Tier 5 applications (`apps/oxidize-cli` and `apps/benchmarks`) identified three solver contract violations and four benchmark timing distortions:

1. **Unguarded Transformer Panic**: `run_ai_transformer` in `apps/oxidize-cli/src/solvers/domains_a.rs` silently clamped `seq_len` and `d_model`, coerced `heads` with `.max(1)`, and called `Encoder::new` without checking `d_model.is_multiple_of(heads)`, causing a panic in `MultiHeadAttention::new` on invalid head counts.
2. **Mislabeled Actuarial Clamping**: `run_actuarial` in `apps/oxidize-cli/src/solvers/domains_b.rs` silently clamped `cfg.age.min(95)` during life-table lookups while emitting the unclamped `cfg.age` in `series`, contradicting the `0..=95` contract documented in `apps/oxidize-cli/src/solvers/schema.rs`.
3. **Config-Echo Climate Solver**: `run_climate_cera` in `apps/oxidize-cli/src/solvers/domains_b.rs` silently clamped `num_levels`, instantiated `Cera`, and echoed config metadata without invoking `Cera::try_predict` or emitting prediction metrics/series.
4. **In-Loop Benchmark Allocations**: `apps/benchmarks/benches/engines_criterion.rs` cloned heap vectors inside `b.iter` for `engine_pde_heat_1d_32` and `engine_spectral_fft_64`, and `apps/benchmarks/benches/domains_criterion.rs` cloned inputs inside `b.iter` for `domain_ai_transformer_enc` and `domain_climate_cera_init` and allocated `DenseVector::zeros(2)` inside `b.iter` for `domain_economics_replicator`.
5. **CLI Discoverability Polish**: `oxidize-cli describe` required `--solver <id>` rather than accepting positional `describe <solver>` and did not print a copy-pasteable example JSON invocation.

## Decision

1. **Strict CLI Solver Contracts (Tier 5 Only)**:
   - Update `run_ai_transformer` to reject `seq_len` outside `1..=64`, `d_model` outside `2..=128`, `heads == 0`, and `!d_model.is_multiple_of(heads)` with structured `Err` messages before calling `Encoder::new`.
   - Update `run_actuarial` to reject `age > 95`, remove `.min(95)` clamping, and emit the validated `age` consistently in both `metrics` and `series`.
   - Update `run_climate_cera` to reject `num_levels` outside `2..=32`, construct a deterministic `(batch_size * num_levels, in_channels)` `DenseMatrix<f32>` atmospheric profile, invoke `Cera::try_predict`, and emit finite prediction metrics (`pred_rows`, `pred_cols`, `pred_mean`, `pred_l2_norm`) alongside non-empty prediction `series` pairs.
2. **Criterion Benchmark Setup Isolation**:
   - Switch `engine_pde_heat_1d_32`, `engine_spectral_fft_64`, `domain_ai_transformer_enc`, and `domain_climate_cera_init` to `b.iter_batched(..., BatchSize::SmallInput)` so input cloning executes outside timed closures.
   - Hoist `let mut deriv = DenseVector::zeros(2);` outside `b.iter` in `domain_economics_replicator`.
3. **CLI Usability Fold-ins**:
   - Accept positional `oxidize-cli describe <solver>` alongside `--solver <id>`, include a validated `example_json` payload in `SolverSchema` and `describe` output, and document `--version`, `list-solvers`, `describe <solver>`, and `--input -` in the root `README.md` Quick Start.

## Consequences

- `oxidize-cli` never panics on invalid transformer parameters, never silently clamps actuarial ages or climate vertical levels, and executes real `Cera::try_predict` forward inference.
- Criterion engine and domain benchmarks measure pure kernel computation without input-cloning or output-buffer allocation noise.
- All changes remain strictly isolated to Tier 5 (`apps/oxidize-cli`, `apps/benchmarks`) and documentation, preserving Tier 3 public APIs and the 5-tier workspace DAG.
